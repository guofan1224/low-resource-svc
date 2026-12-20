#!/usr/bin/env python3
"""Find repeated musical sections and align cuts to timestamped vocal phrases."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import warnings
from pathlib import Path

from common import CACHE, ENGINE, SONGS as ROOT
os.environ.setdefault('MPLCONFIGDIR', str(CACHE / 'matplotlib'))
os.environ.setdefault('NUMBA_CACHE_DIR', str(CACHE / 'numba'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')

import numpy as np
import librosa
from pychorus import find_chorus

warnings.filterwarnings('ignore', category=DeprecationWarning)
FFMPEG = shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg'
FFPROBE = shutil.which('ffprobe') or '/opt/homebrew/bin/ffprobe'


def emit(event, **kwargs):
    print(json.dumps({'event': event, **kwargs}, ensure_ascii=False), flush=True)


# NetEase's chorus annotation is a preview window: it marks roughly where the chorus is, but often starts or
# ends in the middle of a sung line (11-17: about half of the 50 songs, e.g. 烂奇迹 ended 3.6 s into
# 「我只是死在了讨厌的生活里」). The cut is therefore moved onto lyric-line boundaries (snap_to_lines).
SNAP_NEAR = 0.8        # a line starting this close to the annotation edge counts as "on the edge"
LINE_MAX = 6.0         # the annotation start is this far into a line at most to still be "inside" it
END_EXTEND_MAX = 12.0  # finishing the last line never adds more than this
START_PAD = 0.25       # keep consonant onsets
END_PAD = 0.1          # stop just before the next line starts


def lyric_lines(item):
    """Lyric lines (start/end/text, credits removed) from the cached NetEase LRC; [] if unavailable."""
    try:
        from lyrics import fetch, timeline
        return timeline(fetch(item['id']), item['audio']['duration'])
    except Exception as error:  # cut still works without lyrics, just without snapping
        emit('lyrics_unavailable', title=item['title'], error=str(error)[:200])
        return []


def snap_to_lines(lines, start, end, duration):
    """Move [start, end) onto whole lyric lines: begin where a line begins, end where the next one begins."""
    starts = [line['start'] for line in lines]
    if not starts:
        return start, end, 'no lyric lines'
    notes = []
    near = [t for t in starts if abs(t - start) <= SNAP_NEAR]
    if near:
        first = min(near, key=lambda t: abs(t - start))
    else:
        before = [t for t in starts if t < start]
        after = [t for t in starts if t > start]
        if before and start - before[-1] <= LINE_MAX:
            first = before[-1]
            notes.append(f'start moved back {start - first:.1f}s to the start of the line it was inside')
        elif after:
            first = after[0]
            notes.append(f'start moved forward {first - start:.1f}s to the next line')
        else:
            first = start
    kept = [t for t in starts if first <= t <= end - SNAP_NEAR]
    if not kept:
        return max(0, first - START_PAD), end, '; '.join(notes + ['no line inside the end'])
    last = kept[-1]
    following = [t for t in starts if t > last]
    if following and following[0] - end <= END_EXTEND_MAX and following[0] - last <= 12:
        stop = following[0] - END_PAD
    else:
        # The last line is followed by a long gap (interlude, outro): keep at most 12 s of it;
        # the trailing silence of the separated vocal is trimmed afterwards.
        line_end = next(line['end'] for line in lines if line['start'] == last)
        stop = min(line_end, last + 12, end + END_EXTEND_MAX)
    stop = max(stop, min(end, following[0] - END_PAD) if following else end)
    if abs(stop - end) > SNAP_NEAR:
        notes.append(f'end moved {"forward" if stop > end else "back"} {abs(stop - end):.1f}s to the end of the line')
    return max(0, first - START_PAD), min(duration, stop), '; '.join(notes)


def choose_section(item):
    # Manual cuts (12-01): NetEase's annotation sometimes marks the verse, not the hook (只因你太美 marked
    # 16-65 s, which stops right where 「只因你太美 baby」 starts). metadata/chorus-overrides.json:
    # [{"id": 网易云ID, "start": 秒, "end": 秒, "note": "..."}] wins over everything below. Used as given (start =
    # a lyric line start, gets START_PAD; end is exact): snapping would push an end chosen before an outro
    # (雨爱司凤版 stops before a 5 s unlyriced tail) back out to the next line / end of song.
    overrides_path = ROOT / 'metadata/chorus-overrides.json'
    if overrides_path.exists():
        override = next((row for row in json.loads(overrides_path.read_text()) if row['id'] == item['id']), None)
        if override:
            start = max(0, override['start'] - START_PAD)
            end = min(item['audio']['duration'], override['end'])
            return {'start': round(start, 3), 'end': round(end, 3), 'duration': round(end-start, 3),
                    'pychorus_start': None, 'manual_start': override['start'], 'manual_end': override['end'],
                    'method': 'manual override (metadata/chorus-overrides.json)',
                    'snap': '', 'confidence': 'manual', 'alternatives': [], 'human_listened': False}
    annotations_path = ROOT / 'sources/netease-chorus.json'
    if annotations_path.exists():
        annotations = json.loads(annotations_path.read_text()).get('chorus', [])
        annotation = next((row for row in annotations if row['id'] == item['id']), None)
        if annotation:
            start, end = annotation['startTime'] / 1000, annotation['endTime'] / 1000
            source_duration = item['audio']['duration']
            if 0 <= start < end <= source_duration and 10 <= end-start <= 90:
                start, end, note = snap_to_lines(lyric_lines(item), start, end, source_duration)
                return {'start': round(start, 3), 'end': round(end, 3),
                        'duration': round(end-start, 3), 'pychorus_start': None,
                        'platform_start': annotation['startTime'] / 1000,
                        'platform_end': annotation['endTime'] / 1000,
                        'method': 'NetEase chorus annotation snapped to whole lyric lines',
                        'snap': note, 'confidence': 'platform_annotation', 'alternatives': [],
                        'human_listened': False}
    original = ROOT / item['original']
    raw = subprocess.run([FFMPEG, '-v', 'error', '-i', str(original),
                          '-ac', '1', '-ar', '11025', '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    samples = np.frombuffer(raw, dtype='<f4')
    duration = len(samples) / 11025
    spectrum = np.abs(librosa.stft(samples, n_fft=4096, hop_length=1024)) ** 2
    chroma = librosa.feature.chroma_stft(S=spectrum, sr=11025,
                                       n_fft=4096, hop_length=1024, tuning=0)
    # Temporal pooling bounds the quadratic memory cost of the original pychorus algorithm.
    pooled = np.stack([chroma[:, start:start+4].mean(axis=1)
                       for start in range(0, chroma.shape[1], 4)], axis=1)
    detected = find_chorus(pooled, 11025, duration, 25)
    if detected is None:
        detected = find_chorus(pooled, 11025, duration, 15)
    lines = item.get('lyric_lines', [])
    # Drop duplicate cues at the same timestamp.
    lines = [line for index, line in enumerate(lines)
             if not index or line['time'] - lines[index-1]['time'] > 0.05]
    repeated = []
    for first in range(len(lines)):
        for second in range(first + 3, len(lines)):
            if lines[second]['time'] - lines[first]['time'] < 25:
                continue
            if lines[first]['hash'] != lines[second]['hash']:
                continue
            # A maximal run begins here, rather than in the middle of an earlier run.
            if first and lines[first-1]['hash'] == lines[second-1]['hash']:
                continue
            count = 0
            while (first + count < second and second + count < len(lines)
                   and lines[first+count]['hash'] == lines[second+count]['hash']):
                count += 1
            if count < 3:
                continue
            for index in (first, second):
                start = lines[index]['time']
                if start < 12 or start > duration - 28:
                    continue
                endings = [line['time'] for line in lines[index+3:]
                           if 28 <= line['time'] - start <= 46]
                if not endings:
                    continue
                end = min(endings, key=lambda boundary: abs(boundary - start - 36))
                # Favor complete repeated vocal passages close to the musical estimate.
                proximity = max(0, 1 - abs(start - (detected or start)) / 45)
                audio = samples[int(start*11025):int(end*11025)]
                energy = float(np.sqrt(np.mean(audio ** 2)))
                score = 5 * proximity + min(count, 10) * 0.18 + min(energy, 0.3) * 4
                repeated.append({'start': start, 'end': end, 'score': score,
                                 'matched_lines': count, 'energy': energy})
    if repeated:
        best = max(repeated, key=lambda value: value['score'])
        start, end = best['start'], best['end']
        method = ('pychorus + repeated timestamped vocal phrases' if detected is not None
                  else 'repeated timestamped vocal phrases')
        confidence = 'high' if best['matched_lines'] >= 4 else 'medium'
    elif detected is not None and lines:
        starts = [line['time'] for line in lines
                  if 12 <= line['time'] < duration - 28]
        start = min(starts, key=lambda value: abs(value - detected)) if starts else max(12, detected)
        endings = [line['time'] for line in lines if 28 <= line['time'] - start <= 46]
        end = min(endings, key=lambda value: abs(value-start-36)) if endings else min(start+36, duration-1)
        method, confidence = 'pychorus + timestamped phrase boundaries', 'medium'
    elif detected is not None:
        start, end = detected, min(detected+36, duration-1)
        method, confidence = 'pychorus only', 'needs_review'
    else:
        raise ValueError('No reliable repeated section or chorus found')
    # Preserve consonant onsets and stop just before the next vocal phrase.
    start = max(0, start - 0.18)
    end = min(duration, end - 0.08)
    if not 25 <= end - start <= 48:
        raise ValueError(f'Unexpected chorus duration: {end-start:.2f}')
    alternatives = sorted(repeated, key=lambda value: value['score'], reverse=True)[:5]
    return {'start': round(start, 3), 'end': round(end, 3),
            'duration': round(end-start, 3), 'pychorus_start': detected,
            'method': method, 'confidence': confidence,
            'alternatives': alternatives, 'human_listened': False}


def cut(item, index):
    started = time.monotonic()
    result = choose_section(item)
    title = item['title']
    safe = __import__('re').sub(r'[\\/:*?"<>|\x00-\x1f]', '_', title + '_' + item['artist'])[:120]
    destination = ROOT / 'chorus' / f'{index:02d}_{safe}.mp3'
    length = result['duration']
    subprocess.run([FFMPEG, '-v', 'error', '-y', '-ss', str(result['start']),
                    '-i', str(ROOT / item['original']), '-t', str(length),
                    '-vn', '-map_metadata', '-1', '-af',
                    f'afade=t=in:d=0.03,afade=t=out:st={length-0.12:.3f}:d=0.12',
                    '-c:a', 'libmp3lame', '-b:a', '192k', '-ar', '44100',
                    '-metadata', f'title={title}（副歌片段）',
                    '-metadata', f'artist={item["artist"]}', str(destination)],
                   capture_output=True, check=True)
    # Decode the complete final clip and check its measured duration.
    subprocess.run([FFMPEG, '-v', 'error', '-xerror', '-i', str(destination), '-f', 'null', '-'],
                   capture_output=True, check=True)
    actual = float(subprocess.check_output([FFPROBE, '-v', 'error', '-show_entries',
                                            'format=duration', '-of', 'default=nw=1:nk=1',
                                            str(destination)], text=True))
    if abs(actual-length) > 0.1:
        raise ValueError(f'Clip duration mismatch: {actual:.3f} / {length:.3f}')
    result.update(path=str(destination.relative_to(ROOT)), number=index,
                  bytes=destination.stat().st_size, actual_duration=actual,
                  sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                  processing_seconds=round(time.monotonic()-started, 2), decode_ok=True)
    emit('cut', number=index, title=title, start=result['start'], end=result['end'],
         duration=result['duration'], confidence=result['confidence'],
         seconds=result['processing_seconds'])
    return dict(item, chorus=result)


def recut(numbers=None):
    path = ROOT / 'metadata/collection.json'
    collection = json.loads(path.read_text())
    chosen = {int(n) for n in numbers.split(',')} if numbers else None
    for position, item in enumerate(collection):
        number = item['chorus']['number']
        if chosen and number not in chosen:
            continue
        before = (item['chorus']['start'], item['chorus']['end'])
        collection[position] = cut(item, number)
        after = collection[position]['chorus']
        emit('recut', number=number, title=item['title'], before=before,
             after=(after['start'], after['end']), snap=after.get('snap', ''))
        path.write_text(json.dumps(collection, ensure_ascii=False, indent=2))
    emit('recut_done', songs=len(collection))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=int, default=50)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--refresh', action='store_true', help='Recompute existing cuts in place')
    parser.add_argument('--recut', action='store_true',
                        help='Re-cut the songs already in collection.json (same songs, same numbers) with the current rules')
    parser.add_argument('--numbers', help='With --recut: only these numbers')
    args = parser.parse_args()
    if args.recut:
        recut(args.numbers)
        return
    path = ROOT / 'metadata/collection.json'
    previous = json.loads(path.read_text()) if path.exists() else []
    collection = previous if not args.refresh else []
    preferred_order = {item['id']: index for index, item in enumerate(previous)}
    done = {item['id'] for item in collection}
    rejected = {}
    exclusions_path = ROOT / 'metadata/exclusions.json'
    excluded_ids = {row['id'] for row in json.loads(exclusions_path.read_text())} if exclusions_path.exists() else set()
    # These chart entries are English-led, novelty, or predominantly rap (热歌榜 ranks 7/140/161 on 11-16;
    # kept as ids because chart ranks shift every day).
    excluded_chart_ids = {3456047164, 2623879439, 2749525442}
    while len(collection) < args.target:
        manifest = json.loads((ROOT / 'metadata/downloads.json').read_text())
        available = [item for item in manifest if item['status'] == 'downloaded'
                     and item['id'] not in done and item['id'] not in rejected
                     and item['id'] not in excluded_ids
                     and item['id'] not in excluded_chart_ids]
        # request_songs.py sets 'order' (viewer requests first, then chart fill-ups)
        available.sort(key=lambda item: (preferred_order.get(item['id'], 1000 + item.get('order', item['chart_rank']))))
        if not available:
            if not args.watch:
                break
            time.sleep(3)
            continue
        for item in available:
            if len(collection) >= args.target:
                break
            try:
                result = cut(item, len(collection)+1)
                collection.append(result)
                done.add(item['id'])
                path.write_text(json.dumps(collection, ensure_ascii=False, indent=2))
            except Exception as error:
                rejected[item['id']] = str(error)
                emit('cut_failed', title=item['title'], error=str(error)[:500])
                (ROOT / 'metadata/cut-errors.json').write_text(json.dumps(rejected, ensure_ascii=False, indent=2))
        if not args.watch:
            break
    emit('complete', clips=len(collection), target=args.target)
    if len(collection) < args.target:
        raise SystemExit(f'Only {len(collection)} usable choruses; target={args.target}')


if __name__ == '__main__':
    main()
