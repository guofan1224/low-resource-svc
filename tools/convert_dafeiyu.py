#!/usr/bin/env python3
"""Convert verified vocals with the active Dafeiyu model (models/active-model.json)."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from common import (ENGINE, LAB, RESULTS, SINGLES, SONGS, load_active_model,
                    reusable_result, run_signature, safe_name, save_json, sha256)

PARAMETERS = {'pitch': 0, 'f0_method': 'rmvpe', 'index_rate': 0.5,
              'volume_envelope': 1.0, 'protect': 0.33, 'embedder_model': 'contentvec',
              'inference_engine': 'torch', 'sid': 0}


def emit(event, **fields):
    print(json.dumps({'event': event, **fields}, ensure_ascii=False), flush=True)


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def run(command):
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace')[-2000:])
    return result


def local_title(source, title=None):
    if title:
        return safe_name(title)
    # 单曲/<歌名>/人声.wav, written by `run.sh separate --input`, is named after its folder.
    if source.stem == '人声' and source.parent.parent == SINGLES.resolve():
        return source.parent.name
    return safe_name(source.stem)


def select_items(args):
    if args.input:
        source = args.input.resolve(strict=True)
        digest = sha256(source)
        return [{'id': digest, 'number': 1, 'title': local_title(source, args.title),
                 'artist': '本地输入', 'path': str(source), 'format': {'sha256': digest},
                 'local': True}]
    items = json.loads((SONGS / 'metadata/vocals.json').read_text())
    if not items or len({item['id'] for item in items}) != len(items):
        raise ValueError('Vocal manifest is empty or has duplicate song IDs')
    if args.numbers:
        chosen = {int(value) for value in args.numbers.split(',')}
        missing = chosen - {row['number'] for row in items}
        if missing:
            raise ValueError(f'Song numbers absent from manifest: {sorted(missing)}')
        items = [row for row in items if row['number'] in chosen]
    return sorted(items, key=lambda row: row['number'])


def convert(item, converter, spec, parameters, signature, out, ffmpeg):
    import numpy as np
    import soundfile as sf
    import torch
    started = time.monotonic()
    source = SONGS / item['path']
    audio, rate = sf.read(source, dtype='float32')
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Input must be finite, nonempty mono vocal audio')
    duration = len(audio) / rate
    stem = f"{item['title']}_大肥鱼" if item.get('local') else f"{item['number']:02d}_{item['title']}_大肥鱼"
    name = safe_name(stem)
    wav, mp3 = out / 'wav' / f'{name}.wav', out / 'mp3' / f'{name}.mp3'
    prepared, raw = out / '.work/input.wav', out / '.work/raw.wav'
    wav_part, mp3_part = out / '.work/output.wav', out / '.work/output.mp3'
    # Remove stale temporary output before calling an upstream converter.
    raw.unlink(missing_ok=True)
    tail = 0.35
    sf.write(prepared, np.pad(audio, (0, round(tail * rate))), rate, subtype='PCM_16')
    emit('start', number=item['number'], title=item['title'], input_seconds=duration)
    conversion_started = time.monotonic()
    try:
        converter.convert_audio(audio_input_path=str(prepared), audio_output_path=str(raw),
                                model_path=str(LAB / spec['model']['path']),
                                index_path=str(LAB / spec['index']['path']),
                                export_format='WAV', **parameters)
        if converter.config.device == 'mps':
            torch.mps.synchronize()
        conversion_seconds = time.monotonic() - conversion_started
        generated, output_rate = sf.read(raw, dtype='float32')
        if generated.ndim != 1 or not len(generated) or not np.isfinite(generated).all():
            raise ValueError('Invalid generated vocal waveform')
        raw_seconds = len(generated) / output_rate
        if abs(raw_seconds - (duration + tail)) > 0.3:
            raise ValueError(f'Unexpected RVC output duration: {raw_seconds} / {duration + tail}')
        target_frames = round(duration * output_rate)
        padding = max(0, target_frames - len(generated))
        if padding > round(output_rate * 0.05):
            raise ValueError('RVC lost more than the protective tail')
        generated = np.pad(generated, (0, padding))[:target_frames]
        peak = float(np.max(np.abs(generated)))
        rms = float(np.sqrt(np.mean(generated ** 2)))
        if peak < 0.01 or rms < 0.0005:
            raise ValueError(f'Generated vocal is unexpectedly quiet: peak={peak}, rms={rms}')
        gain = min(1.0, 0.95 / peak)
        generated *= gain
        fade = min(round(0.003 * output_rate), len(generated) // 4)
        if fade:
            generated[:fade] *= np.linspace(0, 1, fade)
            generated[-fade:] *= np.linspace(1, 0, fade)
        sf.write(wav_part, generated, output_rate, subtype='PCM_16')
        run([ffmpeg, '-v', 'error', '-y', '-i', str(wav_part), '-map_metadata', '-1',
             '-c:a', 'libmp3lame', '-b:a', '192k', '-ar', '44100',
             '-metadata', f"title={item['title']}（大肥鱼）", '-metadata', 'artist=大肥鱼（RVC）',
             '-metadata', f"comment={spec['release']}; original={item['artist']}; pitch={parameters['pitch']}",
             str(mp3_part)])
        for path in (wav_part, mp3_part):
            run([ffmpeg, '-v', 'error', '-xerror', '-i', str(path), '-f', 'null', '-'])
        wav_part.replace(wav)
        mp3_part.replace(mp3)
        result = {'id': item['id'], 'number': item['number'], 'title': item['title'],
                  'original_artist': item['artist'], 'source_vocal': item['path'],
                  'source_sha256': item['format']['sha256'], 'signature': signature,
                  'release': spec['release'], 'wav': str(wav.relative_to(out)),
                  'mp3': str(mp3.relative_to(out)), 'source_seconds': duration,
                  'raw_output_seconds': raw_seconds, 'output_seconds': len(generated) / output_rate,
                  'sample_rate': output_rate, 'channels': 1, 'subtype': 'PCM_16',
                  'peak': float(np.max(np.abs(generated))),
                  'rms_dbfs': float(20 * np.log10(np.sqrt(np.mean(generated ** 2)))),
                  'peak_gain': gain, 'tail_input_padding_seconds': tail,
                  'output_padded_frames': padding, 'time_stretch_applied': False,
                  'conversion_seconds': conversion_seconds,
                  'total_processing_seconds': time.monotonic() - started,
                  'device': converter.config.device, 'parameters': parameters,
                  'wav_sha256': sha256(wav), 'mp3_sha256': sha256(mp3),
                  'decode_ok': True, 'human_listened': False, 'created_at': now()}
        emit('converted', number=item['number'], title=item['title'],
             seconds=round(result['total_processing_seconds'], 2), device=converter.config.device)
        return result
    finally:
        for path in (prepared, raw, wav_part, mp3_part):
            path.unlink(missing_ok=True)


def write_playlist(out, results):
    lines = ['#EXTM3U']
    for row in results:
        lines.extend([f"#EXTINF:{row['output_seconds']:.3f},{row['title']}（大肥鱼）", row['mp3']])
    (out / '播放列表.m3u8').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--numbers', help='Comma-separated collection numbers; default: entire collection')
    group.add_argument('--input', type=Path, help='A local mono dry-vocal WAV (use separate first for a song mix)')
    parser.add_argument('--title', help='Song name for --input (default: folder name of 单曲/<歌名>/人声.wav, else file name)')
    parser.add_argument('--output', type=Path, help='Default: AI翻唱/成品/<模型版本>/, or AI翻唱/单曲/<歌名>/<模型版本>/ for --input')
    parser.add_argument('--pitch', type=int, default=0)
    parser.add_argument('--index-rate', type=float, default=0.5)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps'], default='auto')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.index_rate <= 1:
        parser.error('--index-rate must be between 0 and 1')
    spec = load_active_model()
    items = select_items(args)
    parameters = dict(PARAMETERS, pitch=args.pitch, index_rate=args.index_rate)
    signature = run_signature(spec, parameters)
    if args.title and not args.input:
        parser.error('--title requires --input')
    default = RESULTS / spec['release']
    if args.input:
        default = SINGLES / items[0]['title'] / spec['release']
    out = (args.output or default).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / '.convert.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'Another conversion is writing to {out}')
    info_path = out / 'run-info.json'
    info = json.loads(info_path.read_text()) if info_path.exists() else None
    if info and info.get('signature') != signature:
        raise SystemExit('Output belongs to a different model/parameter set; choose another --output')
    result_path = out / 'results.json'
    results = json.loads(result_path.read_text()) if result_path.exists() else []
    if results and not info:
        raise SystemExit('Existing results lack a run manifest; choose another --output')
    # Check the actual input before trusting a previous manifest or skipping an item.
    for item in items:
        if sha256(SONGS / item['path']) != item['format']['sha256']:
            raise ValueError(f"Input differs from vocal manifest: {item['path']}")
    previous = {row['id']: row for row in results}
    pending = [item for item in items if args.force or item['id'] not in previous
               or not reusable_result(previous[item['id']], item, out, signature)]
    if not pending:
        write_playlist(out, results)
        emit('nothing_to_do', completed=len(results), release=spec['release'], output=str(out))
        return
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise SystemExit('ffmpeg is missing from PATH')
    sys.path.insert(0, str(ENGINE))
    os.chdir(ENGINE)  # Applio resolves rvc/models/... from the working directory (paths above are absolute)
    import faiss
    import torch
    from rvc.infer.infer import VoiceConverter
    class CachedConverter(VoiceConverter):
        def cleanup_model(self):
            pass
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    converter = CachedConverter()
    if args.device != 'auto':
        if args.device == 'mps' and not torch.backends.mps.is_available():
            raise SystemExit('MPS is unavailable in this process')
        converter.config.device = args.device
    if converter.config.device == 'mps':
        converter.config.x_center, converter.config.x_query, converter.config.x_max = 6, 2, 8
    for folder in ('wav', 'mp3', '.work'):
        (out / folder).mkdir(exist_ok=True)
    info = info or {'started_at': now(), 'release': spec['release'], 'model': spec,
                    'signature': signature, 'input': str(args.input or SONGS / 'metadata/vocals.json')}
    info.update(updated_at=now(), requested_numbers=[row['number'] for row in items],
                requested_device=args.device, device=converter.config.device, status='running')
    save_json(info_path, info)
    emit('ready', device=converter.config.device, remaining=len(pending), release=spec['release'])
    try:
        for item in pending:
            result = convert(item, converter, spec, parameters, signature, out, ffmpeg)
            results = [row for row in results if row['id'] != result['id']] + [result]
            results.sort(key=lambda row: row['number'])
            save_json(result_path, results)
            write_playlist(out, results)
            emit('progress', completed=len(results), requested=len(items))
        info.update(status='complete', updated_at=now(), completed=len(results))
        save_json(info_path, info)
        # 歌库 is curated by hand (listen, then `run.sh install`), so a new batch never lands there by itself.
    except Exception as error:
        info.update(status='failed', updated_at=now(), error=str(error))
        save_json(info_path, info)
        raise
    finally:
        VoiceConverter.cleanup_model(converter)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    emit('batch_complete', completed=len(results), release=spec['release'], output=str(out))


if __name__ == '__main__':
    main()
