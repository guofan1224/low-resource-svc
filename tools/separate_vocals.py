#!/usr/bin/env python3
"""Prepare the collected choruses as mono PCM WAV vocals for RVC inference."""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import logging
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from common import CACHE, MODELS, SINGLES, SONGS as ROOT, safe_name
WORK = CACHE / 'vocal-separation'
SEPARATION_MODELS = MODELS / 'separation'
for directory in (WORK, ROOT / 'vocals', ROOT / 'logs', ROOT / 'metadata'):
    directory.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(CACHE / 'matplotlib'))
os.environ.setdefault('NUMBA_CACHE_DIR', str(CACHE / 'numba'))
os.environ.setdefault('TMPDIR', str(WORK))

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from audio_separator.separator import Separator
from audio_separator.separator.architectures import mdx_separator

MODEL = 'UVR-MDX-NET-Voc_FT.onnx'
FFMPEG = shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg'
ORIGINAL_SESSION = ort.InferenceSession


def emit(event, **kwargs):
    print(json.dumps({'event': event, **kwargs}, ensure_ascii=False), flush=True)


def run(command):
    return subprocess.run(command, capture_output=True, check=True)


def load_separator(device, threads, stem='Vocals'):
    def session(*args, **kwargs):
        options = kwargs.get('sess_options') or ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        kwargs['sess_options'] = options
        kwargs['providers'] = (['CoreMLExecutionProvider', 'CPUExecutionProvider']
                               if device == 'coreml' else ['CPUExecutionProvider'])
        return ORIGINAL_SESSION(*args, **kwargs)

    class LocalSeparator(Separator):
        def setup_torch_device(self, system_info):
            # Keep spectral operations on CPU; accelerate the ONNX network with CoreML if selected.
            self.torch_device_cpu = torch.device('cpu')
            self.torch_device = self.torch_device_cpu
            self.torch_device_mps = None
            self.onnx_execution_provider = (['CoreMLExecutionProvider', 'CPUExecutionProvider']
                                            if device == 'coreml' else ['CPUExecutionProvider'])

    ort.InferenceSession = session
    torch.set_num_threads(min(threads, 4))
    torch.set_num_interop_threads(1)
    # Keep a compact heartbeat in the batch log instead of terminal progress bars.
    def progress(iterable, *args, **kwargs):
        last = time.monotonic()
        total = len(iterable) if hasattr(iterable, '__len__') else None
        for index, value in enumerate(iterable):
            if time.monotonic() - last > 15:
                emit('separating', window=index, total=total)
                last = time.monotonic()
            yield value
    mdx_separator.tqdm = progress
    separator = LocalSeparator(
        log_level=logging.ERROR,
        model_file_dir=str(SEPARATION_MODELS),
        output_dir=str(WORK), output_format='WAV', output_single_stem=stem,
        use_soundfile=True, sample_rate=44100,
        mdx_params={'hop_length': 1024, 'segment_size': 256,
                    'overlap': 0.25, 'batch_size': 1, 'enable_denoise': False},
    )
    started = time.monotonic()
    separator.load_model(model_filename=MODEL)
    emit('model_loaded', device=device, threads=threads,
         seconds=round(time.monotonic()-started, 2))
    return separator


def validate(path, expected_duration):
    info = sf.info(str(path))
    if info.channels != 1 or info.samplerate != 44100 or info.subtype != 'PCM_16':
        raise ValueError(f'Unexpected WAV format: {info}')
    data, rate = sf.read(str(path), dtype='float32')
    duration = len(data) / rate
    if abs(duration-expected_duration) > 2 / rate:
        raise ValueError(f'Duration mismatch: {duration} / {expected_duration}')
    if not np.isfinite(data).all():
        raise ValueError('Non-finite samples in vocal audio')
    rms = float(np.sqrt(np.mean(data**2)))
    peak = float(np.max(np.abs(data)))
    if rms < 0.0005 or peak < 0.01:
        raise ValueError(f'Unexpectedly quiet vocal: rms={rms}, peak={peak}')
    result = run([FFMPEG, '-v', 'error', '-xerror', '-i', str(path), '-f', 'null', '-'])
    if result.stderr:
        raise ValueError(result.stderr.decode(errors='replace')[:500])
    return {'sample_rate': rate, 'channels': 1, 'subtype': info.subtype,
            'frames': len(data), 'duration': duration, 'rms_dbfs': round(20*np.log10(rms), 2),
            'peak': peak, 'decode_ok': True,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'bytes': path.stat().st_size}


# The cut ends where the next lyric line begins (cut_choruses.snap_to_lines), so a line followed by an interlude
# leaves seconds of silence in the vocal stem: trim it, keeping a short tail for the last note's release.
TAIL_KEEP = 0.5
SILENT_RATIO = 0.08   # frame RMS below this share of the loud (p90) frames counts as silence
EDGE_SINGING = 0.35   # an edge frame above this share of p90 means the cut is still inside a sung note


def vocal_profile(data, rate, hop=0.02):
    step = int(hop * rate)
    frames = np.array([np.sqrt(np.mean(data[i:i + step] ** 2)) for i in range(0, len(data) - step + 1, step)])
    return frames, float(np.percentile(frames, 90)) or 1e-9, step


QUIET_START = 0.25    # a start frame must be this quiet (share of p90) to move the start there


def quiet_start_shift(separated, offset, before=0.5, after=0.3):
    """Seconds to move the start (negative = earlier) to a pause near the planned start
    (planned = START_PAD before the lyric timestamp; +0.3 reaches at most 0.05 s past the timestamp, so the
    first syllable is never chopped — a bit of the previous word's tail is the lesser evil).
    Fast songs that never pause between lines have no quiet frame: the start stays where it was."""
    data, rate = sf.read(str(separated), dtype='float32', always_2d=True)
    mono = data.mean(axis=1)
    frames, loud, step = vocal_profile(mono, rate)
    first = max(0, int((offset - before) * rate) // step)
    last = min(len(frames), int((offset + after) * rate) // step + 1)
    if last <= first:
        return 0.0
    planned = int(offset * rate) // step
    if frames[min(planned, len(frames) - 1)] <= QUIET_START * loud:
        return 0.0  # already starts in a pause
    # Of the quiet frames (pauses between syllables or lines) take the one closest to the lyric timestamp,
    # which sits START_PAD after the planned start: that is most likely the gap before the line.
    stamp = int((offset + 0.25) * rate) // step
    quiet = [i for i in range(first, last) if frames[i] <= QUIET_START * loud]
    if not quiet:
        return 0.0
    best = min(quiet, key=lambda i: abs(i - stamp))
    return round((best * step) / rate - offset, 3)


# 11-18: the last chorus line before an interlude has no end in the LRC (only the next line's start, after the
# interlude), so the cut ran up to 12 s into the interlude. When the stem has sound there (instrument bleed in the
# separated vocals, e.g. 父亲 live cover: 6 s silence then 2 s of bleed) the trailing-silence trim kept everything.
# Now: once the last lyric line has started, the first pause of GAP_AFTER_LAST seconds ends the song.
GAP_AFTER_LAST = 1.2
LAST_LINE_MIN = 0.8   # look for the pause only this long after the last line starts (its first syllable)
KEEP_MIN_SECONDS = 12.0   # never let that cut leave less than this …
KEEP_MIN_SHARE = 0.6      # … or less than this share of the clip


def last_line_cut(frames, loud, step, rate, last_line):
    """Sample index where the vocal stops after the last lyric line (start of the first long pause), or None."""
    if last_line is None:
        return None
    silent = frames <= SILENT_RATIO * loud
    need = int(GAP_AFTER_LAST * rate) // step
    run = 0
    for i in range(max(0, int((last_line + LAST_LINE_MIN) * rate) // step), len(frames)):
        run = run + 1 if silent[i] else 0
        if run >= need:
            return (i - run + 1) * step
    return None


def trim_tail(path, last_line=None):
    """Drop trailing silence (and anything after the pause that follows the last lyric line, see GAP_AFTER_LAST)
    from a mono PCM_16 WAV; last_line = seconds into the file where the last lyric line starts.
    Returns (seconds removed, edge levels)."""
    data, rate = sf.read(str(path), dtype='float32')
    frames, loud, step = vocal_profile(data, rate)
    stop = last_line_cut(frames, loud, step, rate, last_line)
    # Lyrics that do not match the recording (a cover with another arrangement, e.g. 青春修炼手册 karin: the LRC
    # has an 18 s hole where she still sings) would chop off real singing: keep the clip, say so.
    if stop is not None and (stop < KEEP_MIN_SECONDS * rate or stop < KEEP_MIN_SHARE * len(data)):
        emit('last_line_gap_ignored', file=Path(path).name, at=round(stop / rate, 2),
             length=round(len(data) / rate, 2), hint='lyrics may not match this recording: listen to the tail')
        stop = None
    active = np.nonzero(frames[:(stop // step) if stop is not None else len(frames)] > SILENT_RATIO * loud)[0]
    removed = 0.0
    if len(active):
        keep = min(len(data), (active[-1] + 1) * step + int(TAIL_KEEP * rate))
        if len(data) - keep > int(0.3 * rate):
            removed = (len(data) - keep) / rate
            data = data[:keep].copy()
            fade = int(0.08 * rate)
            data[-fade:] *= np.linspace(1, 0, fade)
            sf.write(str(path), data, rate, subtype='PCM_16')
            frames, loud, step = vocal_profile(data, rate)
    edges = {'start': round(float(frames[:2].max() / loud), 2),
             'end': round(float(frames[-15:-9].max() / loud), 2) if len(frames) > 15 else 0.0}
    return removed, edges


def last_line_start(item, vocal_start, vocal_end):
    """Seconds into the vocal clip where the last lyric line inside it starts (None without timed lyrics)."""
    try:
        from lyrics import fetch, timeline
        lines = timeline(fetch(item['id']), item['audio']['duration'])
    except Exception as error:  # no lyrics: only the trailing-silence trim applies
        emit('lyrics_unavailable', title=item['title'], error=str(error)[:200])
        return None
    starts = [line['start'] - vocal_start for line in lines if vocal_start - 0.5 <= line['start'] < vocal_end - 1]
    return max(starts) if starts else None


def process(item, separator, device):
    started = time.monotonic()
    clip = item['chorus']
    index = clip['number']
    target = ROOT / 'vocals' / (Path(clip['path']).stem + '.wav')
    part = target.with_name(target.stem + '.part.wav')
    # Separation context improves the edges, and avoids using the re-encoded MP3 preview as input.
    start = max(0, clip['start'] - 2)
    end = min(item['audio']['duration'], clip['end'] + 2)
    offset = clip['start'] - start
    prepared = WORK / f'{index:02d}-input.wav'
    emit('start', number=index, title=item['title'], duration=clip['duration'], device=device)
    try:
        run([FFMPEG, '-v', 'error', '-y', '-ss', str(start), '-i', str(ROOT / item['original']),
             '-t', str(end-start), '-vn', '-ac', '2', '-ar', '44100',
             '-c:a', 'pcm_f32le', str(prepared)])
        filenames = separator.separate(str(prepared), custom_output_names={'Vocals': f'{index:02d}-vocal'})
        if len(filenames) != 1:
            raise ValueError(f'Expected only vocal output, got {filenames}')
        separated = Path(filenames[0])
        if not separated.is_absolute():
            separated = WORK / separated
        # The cut starts START_PAD before the first lyric timestamp; the previous line's held note may still be
        # sounding there. Start at the quietest point just around it instead (between two sung lines).
        shift = quiet_start_shift(separated, offset)
        length = clip['duration'] - shift
        run([FFMPEG, '-v', 'error', '-y', '-ss', f'{offset + shift:.6f}', '-i', str(separated),
             '-t', f'{length:.6f}', '-map_metadata', '-1', '-ac', '1', '-ar', '44100',
             '-af', f"afade=t=in:d=0.02,afade=t=out:st={length-0.02:.6f}:d=0.02",
             '-c:a', 'pcm_s16le', str(part)])
        removed, edges = trim_tail(part, last_line_start(item, clip['start'] + shift, clip['start'] + length))
        measurement = validate(part, length - removed)
        if edges['start'] > EDGE_SINGING or edges['end'] > EDGE_SINGING:
            emit('edge_singing', number=index, title=item['title'], **edges,
                 hint='still singing at the cut edge: listen, the lyric timestamps may be off')
        part.replace(target)
        source_data, _ = sf.read(str(prepared), dtype='float32', always_2d=True)
        source_start = round(offset * 44100)
        source_samples = source_data[source_start:source_start+measurement['frames']].mean(axis=1)
        source_rms = float(np.sqrt(np.mean(source_samples**2)))
        result = {'id': item['id'], 'number': index, 'title': item['title'], 'artist': item['artist'],
                  'source_original': item['original'], 'source_chorus': clip['path'],
                  'source_sha256': item['sha256'],
                  'source_start': clip['start'], 'source_end': clip['end'],
                  'vocal_start': round(clip['start'] + shift, 3),
                  'vocal_end': round(clip['start'] + shift + measurement['duration'], 3),
                  'trimmed_tail_seconds': round(removed, 3), 'edge_levels': edges,
                  'path': str(target.relative_to(ROOT)), 'model': MODEL,
                  'device': device, 'format': measurement,
                  'processing_seconds': round(time.monotonic()-started, 3),
                  'original_mix_rms_dbfs': round(20*np.log10(max(source_rms, 1e-12)), 2),
                  'human_listened': False,
                  'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
        emit('complete', number=index, title=item['title'], seconds=result['processing_seconds'],
             duration=measurement['duration'], rms_dbfs=measurement['rms_dbfs'])
        prepared.unlink(missing_ok=True)
        separated.unlink(missing_ok=True)
        gc.collect()
        return result
    finally:
        if part.exists():
            part.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['coreml', 'cpu'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--numbers', help='Comma-separated chorus numbers to process')
    group.add_argument('--input', type=Path, help='Separate a local song mix instead of the collection')
    parser.add_argument('--output', type=Path, help='Local --input vocal WAV destination (default: AI翻唱/单曲/<歌名>/人声.wav)')
    parser.add_argument('--title', help='Song name for a local --input (default: input file name)')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    lock = (WORK / '.separation.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another song separation is using this workspace')
    if args.threads < 1:
        parser.error('--threads must be positive')
    if args.output and not args.input:
        parser.error('--output requires --input')
    if args.title and not args.input:
        parser.error('--title requires --input')
    if args.input:
        separate_local(args)
        return
    items = json.loads((ROOT / 'metadata/collection.json').read_text())
    all_ids = {item['id'] for item in items}
    if args.numbers:
        chosen = {int(number) for number in args.numbers.split(',')}
        if chosen - {row['chorus']['number'] for row in items}:
            parser.error('Requested numbers are missing from collection.json')
        items = [item for item in items if item['chorus']['number'] in chosen]
    output = ROOT / 'metadata/vocals.json'
    results = json.loads(output.read_text()) if output.exists() else []
    # A refreshed collection must not feed removed songs back into conversion.
    results = [row for row in results if row['id'] in all_ids]
    collection = {item['id']: item for item in items}
    finished = {item['id'] for item in results
                if item['id'] in collection and (ROOT / item['path']).is_file()
                and hashlib.sha256((ROOT / item['path']).read_bytes()).hexdigest() == item['format']['sha256']
                and item['source_sha256'] == collection[item['id']]['sha256']
                and item['number'] == collection[item['id']]['chorus']['number']
                and item['source_start'] == collection[item['id']]['chorus']['start']
                and item['source_end'] == collection[item['id']]['chorus']['end']}
    if not args.force:
        items = [item for item in items if item['id'] not in finished]
    if not items:
        from common import save_json
        save_json(output, results)
        emit('nothing_to_do', completed=len(finished))
        return
    model_path = SEPARATION_MODELS / MODEL
    run_info = {'model': MODEL, 'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
                'audio_separator': importlib.metadata.version('audio-separator'),
                'onnxruntime': ort.__version__, 'torch': torch.__version__,
                'device': args.device, 'threads': args.threads,
                'params': {'segment_size': 256, 'overlap': 0.25, 'enable_denoise': False},
                'context_seconds': 2, 'format': 'mono 44100 Hz PCM_16 WAV'}
    (ROOT / f'metadata/vocal-run-{args.device}.json').write_text(json.dumps(run_info, ensure_ascii=False, indent=2))
    separator = load_separator(args.device, args.threads)
    for item in items:
        try:
            result = process(item, separator, args.device)
            results = [row for row in results if row['id'] != result['id']] + [result]
            results.sort(key=lambda row: row['number'])
            output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
            emit('progress', completed=len(results), total=len(collection))
        except Exception as error:
            emit('failed', number=item['chorus']['number'], title=item['title'], error=str(error)[:1500])
            raise
    emit('batch_complete', completed=len(results))


def separate_local(args):
    from common import save_json, sha256
    source = args.input.resolve(strict=True)
    digest = sha256(source)
    title = safe_name(args.title or source.stem)
    output = (args.output or SINGLES / title / '人声.wav').resolve()
    if output.suffix.lower() != '.wav':
        raise ValueError('Local vocal output must have a .wav extension')
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = output.with_suffix('.json')
    if output == source:
        raise ValueError('Vocal output must differ from the input song')
    if output.exists() and not args.force:
        previous = json.loads(metadata.read_text()) if metadata.exists() else {}
        if (previous.get('source_sha256') == digest and previous.get('vocal_sha256') == sha256(output)
                and previous.get('model_sha256') == sha256(SEPARATION_MODELS / MODEL)):
            emit('nothing_to_do', output=str(output))
            return
        raise ValueError('Output already exists with different provenance; use another --output or --force')
    duration = float(subprocess.check_output([
        shutil.which('ffprobe') or '/opt/homebrew/bin/ffprobe', '-v', 'error',
        '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', str(source)], text=True))
    # Decode first: audio-separator copies the input subtype (e.g. MPEG_LAYER_III) into its WAV output.
    prepared = WORK / f'local-{digest[:12]}-input.wav'
    part = output.with_name(output.stem + '.part.wav')
    separated = None
    try:
        run([FFMPEG, '-v', 'error', '-y', '-i', str(source), '-vn', '-ac', '2', '-ar', '44100',
             '-c:a', 'pcm_f32le', str(prepared)])
        separator = load_separator(args.device, args.threads)
        filenames = separator.separate(str(prepared), custom_output_names={'Vocals': f'local-{digest[:12]}'})
        if len(filenames) != 1:
            raise ValueError(f'Expected one vocal stem, got {filenames}')
        separated = Path(filenames[0])
        if not separated.is_absolute():
            separated = WORK / separated
        run([FFMPEG, '-v', 'error', '-y', '-i', str(separated), '-map_metadata', '-1',
             '-ac', '1', '-ar', '44100', '-c:a', 'pcm_s16le', str(part)])
        # Container durations may include a codec delay; allow 150 ms for compressed inputs.
        info = sf.info(part)
        if abs(info.duration - duration) > 0.15:
            raise ValueError('Separated vocal duration differs from source')
        measurement = validate(part, info.duration)
        part.replace(output)
        save_json(metadata, {'title': title, 'source': str(source), 'source_sha256': digest,
                            'vocal_sha256': sha256(output), 'model': MODEL,
                            'model_sha256': sha256(SEPARATION_MODELS / MODEL),
                            'device': args.device, 'format': measurement})
        emit('complete', output=str(output), duration=info.duration)
    finally:
        part.unlink(missing_ok=True)
        prepared.unlink(missing_ok=True)
        if separated:
            separated.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
