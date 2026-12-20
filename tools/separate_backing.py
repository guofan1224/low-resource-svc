#!/usr/bin/env python3
"""伴奏（2026-12-01）：把每首副歌原曲里的伴奏分出来，和换声后的人声对齐，直播唱歌时可以垫在下面。

用分离人声时同一个模型（UVR-MDX-NET-Voc_FT，取 Instrumental 那一轨）、同样的前后 2 秒上下文，
然后按 vocals.json 里这首人声的 vocal_start / vocal_end 截出完全同一段：0 秒 = 人声 mp3 开头，歌词也对得上。
人声是按句子切的，伴奏头尾会突然开始/停，所以加了淡入淡出。

  run.sh backing --library          歌库里装了的、还没有伴奏（或人声重做过）的全做
  run.sh backing --numbers 158,173  只做这几首（歌单编号）
  --force                           重做

结果：AI翻唱/歌单/backing/<同人声文件名>.wav（双声道），metadata/backing.json 记了对应的人声哈希、
原曲里人声 / 伴奏各自的响度（install 按这个比例给伴奏定音量，见 library.py BACKING_*）。
装进歌库：run.sh install 会自动带上伴奏；已经装了的用 run.sh backing-install。
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from common import LIBRARY, sha256, save_json, SONGS as ROOT
from separate_vocals import FFMPEG, MODEL, WORK, emit, load_separator, run

import numpy as np
import soundfile as sf

BACKING = ROOT / 'backing'
MANIFEST = ROOT / 'metadata/backing.json'
FADE_IN = 0.15
FADE_OUT = 1.2


def loudness(path):
    stderr = subprocess.run([FFMPEG, '-hide_banner', '-nostats', '-i', str(path), '-af', 'ebur128=framelog=quiet',
                             '-f', 'null', '-'], capture_output=True, text=True).stderr
    m = re.search(r'I:\s+(-?[\d.]+|-inf) LUFS', stderr[stderr.rfind('Summary'):])
    return None if not m or m.group(1) == '-inf' else float(m.group(1))


def stem_gains(prepared, offset, vocal_path, backing_path):
    """Least-squares mix ≈ a·vocal + b·backing over the clip (edges skipped: fades): the stems come out
    peak-normalized one by one, so a / b give their real level in the original. A tiny residual also proves the
    backing lines up sample for sample with the vocal."""
    mix, rate = sf.read(str(prepared), dtype='float32', always_2d=True)
    voc, _ = sf.read(str(vocal_path), dtype='float32', always_2d=True)
    bk, _ = sf.read(str(backing_path), dtype='float32', always_2d=True)
    start = round(offset * rate)
    n = min(len(voc), len(bk), len(mix) - start)
    edge = min(int(1.5 * rate), n // 4)
    window = slice(edge, n - edge)
    target = mix[start:start + n].mean(axis=1)[window]
    basis = np.stack([voc[:n].mean(axis=1)[window], bk[:n].mean(axis=1)[window]], axis=1)
    (a, b), *_ = np.linalg.lstsq(basis, target, rcond=None)
    residual = target - basis @ np.array([a, b])
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
    return {'vocal': round(float(a), 4), 'backing': round(float(b), 4),
            'residual_db': round(float(db(residual) - db(target)), 1)}


def process(item, vocal, separator):
    started = time.monotonic()
    clip = item['chorus']
    index = clip['number']
    target = BACKING / Path(vocal['path']).name
    part = target.with_name(target.stem + '.part.wav')
    # Same context window as separate_vocals.process, so the stems line up sample for sample.
    start = max(0, clip['start'] - 2)
    end = min(item['audio']['duration'], clip['end'] + 2)
    offset = vocal['vocal_start'] - start
    length = vocal['vocal_end'] - vocal['vocal_start']
    prepared = WORK / f'{index:02d}-backing-input.wav'
    emit('start', number=index, title=item['title'], duration=round(length, 2))
    try:
        run([FFMPEG, '-v', 'error', '-y', '-ss', str(start), '-i', str(ROOT / item['original']),
             '-t', str(end - start), '-vn', '-ac', '2', '-ar', '44100', '-c:a', 'pcm_f32le', str(prepared)])
        filenames = separator.separate(str(prepared), custom_output_names={'Instrumental': f'{index:02d}-backing'})
        if len(filenames) != 1:
            raise ValueError(f'Expected only the instrumental output, got {filenames}')
        separated = Path(filenames[0])
        if not separated.is_absolute():
            separated = WORK / separated
        fade_out = min(FADE_OUT, length / 4)
        run([FFMPEG, '-v', 'error', '-y', '-ss', f'{offset:.6f}', '-i', str(separated), '-t', f'{length:.6f}',
             '-map_metadata', '-1', '-ac', '2', '-ar', '44100',
             '-af', f'afade=t=in:d={FADE_IN},afade=t=out:st={length - fade_out:.6f}:d={fade_out:.3f}',
             '-c:a', 'pcm_s16le', str(part)])
        data, rate = sf.read(str(part), dtype='float32')
        if abs(len(data) / rate - length) > 0.01 or not np.isfinite(data).all():
            raise ValueError(f'bad backing clip: {len(data) / rate:.3f}s / {length:.3f}s')
        gains = stem_gains(prepared, offset, ROOT / vocal['path'], part)
        if gains['residual_db'] > -40:
            raise ValueError(f"backing does not line up with the vocal (residual {gains['residual_db']} dB)")
        part.replace(target)
        result = {'id': item['id'], 'number': index, 'title': item['title'],
                  'path': str(target.relative_to(ROOT)), 'sha256': sha256(target),
                  'vocal_path': vocal['path'], 'vocal_sha256': vocal['format']['sha256'],
                  'vocal_start': vocal['vocal_start'], 'vocal_end': vocal['vocal_end'], 'duration': round(length, 3),
                  # Original singer's stem vs this backing in the original mix (stem files are peak-normalized
                  # separately, so the measured loudness is corrected by the fitted gains): install keeps this balance.
                  'vocal_lufs': round(loudness(ROOT / vocal['path']) + 20 * np.log10(gains['vocal']), 2),
                  'backing_lufs': round(loudness(target) + 20 * np.log10(gains['backing']), 2), 'fit': gains,
                  'model': MODEL, 'processing_seconds': round(time.monotonic() - started, 2),
                  'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
        emit('complete', number=index, title=item['title'], seconds=result['processing_seconds'],
             vocal_lufs=result['vocal_lufs'], backing_lufs=result['backing_lufs'])
        separated.unlink(missing_ok=True)
        gc.collect()
        return result
    finally:
        prepared.unlink(missing_ok=True)
        part.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--numbers', help='歌单编号，逗号分隔')
    group.add_argument('--library', action='store_true', help='歌库里装了的全部')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--device', choices=['coreml', 'cpu'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    lock = (WORK / '.separation.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another song separation is using this workspace')
    collection = {item['id']: item for item in json.loads((ROOT / 'metadata/collection.json').read_text())}
    vocals = {row['id']: row for row in json.loads((ROOT / 'metadata/vocals.json').read_text())}
    if args.library:
        ids = [int(row['id']) for row in json.loads((LIBRARY / 'results.json').read_text())]
    else:
        wanted = {int(n) for n in args.numbers.split(',') if n.strip()}
        ids = [i for i, item in collection.items() if item['chorus']['number'] in wanted]
        missing = wanted - {collection[i]['chorus']['number'] for i in ids}
        if missing:
            parser.error(f'歌单里没有这些编号：{sorted(missing)}')
    done = {row['id']: row for row in (json.loads(MANIFEST.read_text()) if MANIFEST.exists() else [])}
    todo = []
    for song_id in ids:
        item, vocal = collection.get(song_id), vocals.get(song_id)
        if not item or not vocal:
            emit('skipped', id=song_id, reason='不在歌单 / 没分离过人声（单曲不支持）')
            continue
        old = done.get(song_id)
        fresh = (old and old['vocal_sha256'] == vocal['format']['sha256'] and (ROOT / old['path']).is_file()
                 and sha256(ROOT / old['path']) == old['sha256'])
        if fresh and not args.force:
            continue
        todo.append((item, vocal))
    emit('plan', songs=len(todo), already=len(ids) - len(todo))
    if not todo:
        return
    BACKING.mkdir(parents=True, exist_ok=True)
    separator = load_separator(args.device, args.threads, stem='Instrumental')
    failed = []
    for item, vocal in todo:
        try:
            done[item['id']] = process(item, vocal, separator)
            save_json(MANIFEST, sorted(done.values(), key=lambda r: r['number']))
        except Exception as error:  # one broken song must not stop the batch
            failed.append(item['title'])
            emit('failed', number=item['chorus']['number'], title=item['title'], error=str(error)[:300])
    emit('done', made=len(todo) - len(failed), failed=failed)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
