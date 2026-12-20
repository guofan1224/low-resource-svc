#!/usr/bin/env python3
"""Fetch NetEase LRC lyrics and cut them to the chorus so they line up with the converted audio.

歌单:  every converted song gets <out>/歌词/<NN>_<歌名>_大肥鱼.lrc and one <out>/歌词.json
       (default out = 成品/<active release>/, i.e. what 歌库 points to). Times start at 0 = start of the mp3.
单曲:  --single <歌名> writes 单曲/<歌名>/歌词.lrc + 歌词.json for the whole song (found by search or --id).
Raw platform responses are cached in 歌单/lyrics/<id>.json; --refresh re-downloads.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import time
from zoneinfo import ZoneInfo

import requests

from common import RESULTS, SINGLES, SONGS, load_active_model, safe_name, save_json

API = 'https://music.163.com/api'
HEADERS = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://music.163.com/'}
PROXY = {scheme: 'http://127.0.0.1:7890' for scheme in ('http', 'https')}
CACHE = SONGS / 'lyrics'
# Credits look like "<short role>：<name>" (弦乐监制：李朋, 混音/母带 : 黄东山); "他说：" is still lyrics.
CREDIT = re.compile(r'^\s*[^：:，,。\s][^：:，,。]{0,11}(?<![说道问我你他她])\s*[:：]')
NOTICE = re.compile(r'著作权|版权|翻版|授权|未经|不得翻唱|商用')
SINGER_TAG = re.compile(r'[:：]\s*$')  # duet part labels: "Felix Bennett："
STAMP = re.compile(r'\[(\d+):(\d+(?:\.\d+)?)\]')
# A line that only partly overlaps the chorus is shown if at least this much of it is inside.
MIN_OVERLAP = 0.8


def emit(event, **fields):
    print(json.dumps({'event': event, **fields}, ensure_ascii=False), flush=True)


def get_json(path, params):
    last = None
    for attempt in range(4):
        try:  # direct first, then the local proxy the downloader uses
            response = requests.get(f'{API}/{path}', params=params, headers=HEADERS, timeout=(8, 20),
                                    proxies=PROXY if attempt % 2 else None)
            response.raise_for_status()
            return response.json()
        except Exception as error:
            last = error
            time.sleep(0.5 * (attempt + 1))
    raise last


def fetch(song_id, refresh=False):
    cached = CACHE / f'{song_id}.json'
    if cached.exists() and not refresh:
        return json.loads(cached.read_text())
    data = get_json('song/lyric', {'id': song_id, 'lv': -1, 'kv': -1, 'tv': -1})
    if data.get('code') != 200:
        raise ValueError(f'lyric API code {data.get("code")} for {song_id}')
    raw = {'id': song_id, 'lrc': data.get('lrc', {}).get('lyric', ''),
           'translation': data.get('tlyric', {}).get('lyric', ''),
           'source_page': f'https://music.163.com/song?id={song_id}',
           'fetched_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
    save_json(cached, raw)
    return raw


def parse(text):
    """[(seconds, text)] sorted; empty-text stamps are kept as line breaks (they end the previous line)."""
    rows = []
    for line in text.splitlines():
        stamps = STAMP.findall(line)
        content = STAMP.sub('', line).strip()
        if line.lstrip().startswith('{'):  # NetEase JSON credit rows
            continue
        for minute, second in stamps:
            rows.append((int(minute) * 60 + float(second), content))
    return sorted(rows, key=lambda row: row[0])


def timeline(raw, duration):
    """Lyric lines with start/end, credits removed, translation attached by timestamp."""
    rows = parse(raw['lrc'])
    if not rows or any('纯音乐' in text for _, text in rows):
        return []
    translation = {round(t, 2): text for t, text in parse(raw.get('translation', '')) if text}
    lines = []
    for index, (start, text) in enumerate(rows):
        end = rows[index + 1][0] if index + 1 < len(rows) else duration
        if (not text or CREDIT.match(text) or NOTICE.search(text)
                or SINGER_TAG.search(text) or end <= start):
            continue
        line = {'start': round(start, 3), 'end': round(min(end, start + 12, duration), 3), 'text': text}
        if translation.get(round(start, 2)):
            line['translation'] = translation[round(start, 2)]
        lines.append(line)
    return lines


def cut(lines, start, end):
    """Keep lines overlapping [start, end) and shift them so 0 = start of the clip."""
    result = []
    for line in lines:
        overlap = min(line['end'], end) - max(line['start'], start)
        if overlap >= min(MIN_OVERLAP, line['end'] - line['start']) and overlap > 0:
            row = dict(line, start=round(max(0.0, line['start'] - start), 3),
                       end=round(min(end, line['end']) - start, 3))
            result.append(row)
    return result


def stamp(seconds):
    minutes, rest = divmod(max(0.0, seconds), 60)
    return f'[{int(minutes):02d}:{rest:05.2f}]'


def write_lrc(path, title, artist, lines, length):
    out = [f'[ti:{title}]', f'[ar:{artist}]', f'[length:{stamp(length)[1:-1]}]']
    for line in lines:
        out.append(f"{stamp(line['start'])}{line['text']}")
        if line.get('translation'):
            out.append(f"{stamp(line['start'])}{line['translation']}")
    # Blank stamp after the last line so players clear the text when singing stops.
    if lines:
        out.append(stamp(lines[-1]['end']))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(out) + '\n', encoding='utf-8')


def batch(args):
    out = (args.output or RESULTS / load_active_model()['release']).resolve()
    results = json.loads((out / 'results.json').read_text())
    vocals = {row['id']: row for row in json.loads((SONGS / 'metadata/vocals.json').read_text())}
    if args.numbers:
        chosen = {int(value) for value in args.numbers.split(',')}
        results = [row for row in results if row['number'] in chosen]
    index_path = out / '歌词.json'
    index = {row['number']: row for row in
             (json.loads(index_path.read_text()) if index_path.exists() else [])}
    for row in results:
        vocal = vocals.get(row['id'])
        if not vocal:
            emit('skipped', number=row['number'], title=row['title'], reason='not a 歌单 song')
            continue
        try:
            raw = fetch(row['id'], args.refresh)
            full = timeline(raw, vocal['source_end'] + 30)
            # vocal_end: the separated vocal had its trailing silence trimmed (separate_vocals.trim_tail)
            # vocal_start/vocal_end: separate_vocals nudged the start to a quiet point and trimmed trailing silence
            lines = cut(full, vocal.get('vocal_start', vocal['source_start']), vocal.get('vocal_end', vocal['source_end']))
        except Exception as error:
            emit('failed', number=row['number'], title=row['title'], error=str(error)[:300])
            continue
        lrc = Path('歌词') / (Path(row['mp3']).stem + '.lrc')
        write_lrc(out / lrc, f"{row['title']}（大肥鱼）", row['original_artist'], lines, row['output_seconds'])
        index[row['number']] = {'number': row['number'], 'id': row['id'], 'title': row['title'],
                                'artist': row['original_artist'], 'mp3': row['mp3'], 'lrc': str(lrc),
                                'duration': row['output_seconds'],
                                'source_start': vocal.get('vocal_start', vocal['source_start']),
                                'source_end': vocal.get('vocal_end', vocal['source_end']),
                                'source_page': raw['source_page'], 'lines': lines}
        emit('lyrics', number=row['number'], title=row['title'], lines=len(lines))
        if not lines:
            emit('warning', number=row['number'], title=row['title'], reason='no lyric lines inside chorus')
    save_json(index_path, sorted(index.values(), key=lambda row: row['number']))
    emit('done', songs=len(index), output=str(index_path))


def search(query, duration=None):
    data = get_json('search/get', {'s': query, 'type': 1, 'limit': 10})
    songs = data.get('result', {}).get('songs', [])
    if not songs:
        raise SystemExit(f'No NetEase result for {query!r}; pass --id')
    for song in songs:
        song['seconds'] = song.get('duration', 0) / 1000
        song['artist'] = ', '.join(a['name'] for a in song.get('artists', []))
    name, *singers = query.split()

    def score(song):  # lower is better: right title, then right singer, then same length (= same recording)
        value = 0 if song['name'].startswith(name) else 100
        text = f"{song['name']} {song['artist']}"
        value += 0 if not singers or any(singer in text for singer in singers) else 3
        return value + (min(abs(song['seconds'] - duration), 30) if duration else 0)

    songs.sort(key=score)
    for song in songs[:5]:
        emit('candidate', id=song['id'], title=song['name'], artist=song['artist'],
             seconds=round(song['seconds'], 1))
    return songs[0]


def single(args):
    title = safe_name(args.single)
    folder = SINGLES / title
    meta = folder / '人声.json'
    duration = json.loads(meta.read_text())['format']['duration'] if meta.exists() else None
    song_id, artist = args.id, ''
    if not song_id:
        chosen = search(args.query or title, duration)
        song_id, artist = chosen['id'], chosen['artist']
        if duration and abs(chosen['seconds'] - duration) > 3:
            emit('warning', reason=f"closest result is {chosen['seconds']:.1f}s but the song is "
                                   f"{duration:.1f}s; timing may not match, pass --id")
    raw = fetch(song_id, args.refresh)
    length = duration or (parse(raw['lrc'])[-1][0] + 5 if raw['lrc'] else 0)
    lines = timeline(raw, length)
    if not lines:
        raise SystemExit('No timed lyrics for this song (instrumental or missing)')
    write_lrc(folder / '歌词.lrc', title, artist, lines, length)
    save_json(folder / '歌词.json', {'title': title, 'id': song_id, 'artist': artist,
                                     'source_page': raw['source_page'], 'duration': length,
                                     'lines': lines})
    emit('lyrics', title=title, id=song_id, lines=len(lines), output=str(folder / '歌词.lrc'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--numbers', help='歌单 numbers; default all converted songs')
    parser.add_argument('--output', type=Path, help='成品 folder to write into (default: active release)')
    parser.add_argument('--single', metavar='歌名', help='Lyrics for AI翻唱/单曲/<歌名>/ (whole song)')
    parser.add_argument('--query', help='Search words for --single, e.g. "晴天 周杰伦" (default: 歌名)')
    parser.add_argument('--id', type=int, help='NetEase song id for --single, skips searching')
    parser.add_argument('--refresh', action='store_true', help='Re-download instead of using the cache')
    args = parser.parse_args()
    if (args.query or args.id) and not args.single:
        parser.error('--query/--id need --single')
    if args.single and (args.numbers or args.output):
        parser.error('--single cannot be combined with --numbers/--output')
    single(args) if args.single else batch(args)


if __name__ == '__main__':
    main()
