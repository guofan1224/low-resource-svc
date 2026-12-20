#!/usr/bin/env python3
"""Collect complete, publicly playable chart recordings through the local proxy."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from common import CACHE, ENGINE, SONGS as ROOT
PROXIES = {scheme: 'http://127.0.0.1:7890' for scheme in ('http', 'https')}
HEADERS = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://music.163.com/'}
FFPROBE = shutil.which('ffprobe') or '/opt/homebrew/bin/ffprobe'


def emit(event, **kwargs):
    print(json.dumps({'event': event, **kwargs}, ensure_ascii=False), flush=True)


def get_json(url, **kwargs):
    last = None
    for attempt in range(3):
        try:
            response = requests.get(url, headers=HEADERS, proxies=PROXIES,
                                    timeout=(10, 35), **kwargs)
            response.raise_for_status()
            return response.json()
        except Exception as error:
            last = error
            time.sleep(0.7 * (attempt + 1))
    raise last


def probe(path):
    result = subprocess.run([FFPROBE, '-v', 'error', '-show_format',
                             '-show_streams', '-of', 'json', str(path)],
                            capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    stream = next(s for s in data['streams'] if s['codec_type'] == 'audio')
    return {'duration': float(data['format']['duration']),
            'codec': stream.get('codec_name'), 'sample_rate': stream.get('sample_rate'),
            'channels': stream.get('channels'),
            'bit_rate': int(data['format'].get('bit_rate', 0))}


def safe_name(text):
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]', '_', text).strip()[:100]


def eligible(track):
    name = track['name']
    artists = ', '.join(a['name'] for a in track['artists'])
    # Prefer melodic Chinese songs; omit instrumentals, novelty speech and rap-led tracks.
    if not re.search(r'[\u3400-\u9fff]', name):
        return False
    if re.search(r'DJ|伴奏|纯音乐|钢琴|慌啥子嘛|诀别书|黑人版|加速|变速|串烧', name, re.I):
        return False
    if re.search(r'TizzyT|Top Barry|INDEcompany|Wiz_H|派伟俊|mac ova seas|TINY7|Vansdaddy|王以太|艾热|谢帝|艾志恒|江辰|贾格|Starling8|满舒克|Jony J|DOUDOU|Tlatre|C.HØPE', artists, re.I):
        return False
    return 100 <= track['duration'] / 1000 <= 480


def download_one(candidate, audio_info):
    item = dict(candidate)
    name = f"{item['chart_rank']:03d}_{safe_name(item['title'])}_{safe_name(item['artist'])}"
    destination = ROOT / 'originals' / f'{name}.{audio_info.get("type") or "mp3"}'
    part = destination.with_suffix(destination.suffix + '.part')
    try:
        if not destination.exists():
            url = audio_info['url']
            if url.startswith('http://'):
                url = 'https://' + url[7:]
            with requests.get(url, headers=HEADERS, proxies=PROXIES,
                              timeout=(12, 60), stream=True) as response:
                response.raise_for_status()
                with part.open('wb') as file:
                    for chunk in response.iter_content(256 * 1024):
                        if chunk:
                            file.write(chunk)
            part.replace(destination)
        measured = probe(destination)
        expected = item['expected_duration']
        if abs(measured['duration'] - expected) > max(5, expected * 0.035):
            raise ValueError(f"duration mismatch: {measured['duration']:.2f} / {expected:.2f}")
        if destination.stat().st_size < 400000:
            raise ValueError('audio file is unexpectedly small')
        lyric_data = get_json('https://music.163.com/api/song/lyric',
                              params={'id': item['id'], 'lv': -1, 'kv': -1, 'tv': -1})
        lyric_text = lyric_data.get('lrc', {}).get('lyric', '')
        if '纯音乐，请欣赏' in lyric_text or '纯音乐,请欣赏' in lyric_text:
            raise ValueError('Platform marks this recording as instrumental-only')
        # Only timestamps and hashes are saved; lyric text is used transiently for alignment.
        lines = []
        for line in lyric_text.splitlines():
            stamps = re.findall(r'\[(\d+):(\d+(?:\.\d+)?)\]', line)
            content = re.sub(r'\[[^]]*\]', '', line).strip()
            normalized = re.sub(r'[^\w\u3400-\u9fff]', '', content).lower()
            if not normalized or re.search(r'作词|作曲|编曲|制作人|混音|录音|母带|出品|发行|版权|词：|曲：', content):
                continue
            for minute, second in stamps:
                timestamp = int(minute) * 60 + float(second)
                if 0 <= timestamp < measured['duration']:
                    lines.append({'time': timestamp,
                                  'hash': hashlib.sha256(normalized.encode()).hexdigest()[:20],
                                  'chars': len(normalized)})
        lines.sort(key=lambda value: value['time'])
        item.update(status='downloaded', original=str(destination.relative_to(ROOT)),
                    original_bytes=destination.stat().st_size, audio=measured,
                    source_audio_url=audio_info['url'], source_bitrate=audio_info.get('br'),
                    sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                    lyric_lines=lines, retrieved_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
        emit('downloaded', title=item['title'], artist=item['artist'], rank=item['chart_rank'],
             seconds=round(measured['duration'], 2), bytes=item['original_bytes'])
        return item
    except Exception as error:
        if part.exists():
            part.unlink()
        item.update(status='failed', error=str(error)[:500])
        emit('failed', title=item['title'], error=item['error'])
        return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=int, default=50)
    args = parser.parse_args()
    for directory in ('sources', 'originals', 'chorus', 'metadata', 'logs'):
        (ROOT / directory).mkdir(exist_ok=True)
    chart = get_json('https://music.163.com/api/playlist/detail', params={'id': 3778678})
    (ROOT / 'sources/netease-hot.json').write_text(json.dumps(chart, ensure_ascii=False, indent=2))
    candidates, seen = [], set()
    exclusions_path = ROOT / 'metadata/exclusions.json'
    excluded_ids = {row['id'] for row in json.loads(exclusions_path.read_text())} if exclusions_path.exists() else set()
    for rank, track in enumerate(chart['result']['tracks'], 1):
        if track['id'] in excluded_ids or not eligible(track):
            continue
        key = re.sub(r'[（(].*', '', track['name']).strip().lower()
        if key in seen:
            continue
        seen.add(key)
        candidates.append({'id': track['id'], 'title': track['name'],
                           'artist': ', '.join(a['name'] for a in track['artists']),
                           'album': track.get('album', {}).get('name', ''),
                           'chart': '网易云音乐热歌榜', 'chart_rank': rank,
                           'chart_updated_ms': chart['result'].get('updateTime'),
                           'chart_url': 'https://music.163.com/discover/toplist?id=3778678',
                           'source_page': f"https://music.163.com/song?id={track['id']}",
                           'expected_duration': track['duration'] / 1000})
    (ROOT / 'metadata/candidates.json').write_text(json.dumps(candidates, ensure_ascii=False, indent=2))
    ids = [item['id'] for item in candidates]
    resolved = {}
    for offset in range(0, len(ids), 100):
        payload = get_json('https://music.163.com/api/song/enhance/player/url',
                           params={'ids': json.dumps(ids[offset:offset+100]), 'br': 320000})
        for info in payload.get('data', []):
            if info.get('url') and info.get('code') == 200 and not info.get('freeTrialInfo'):
                resolved[info['id']] = info
    missing = [identifier for identifier in ids if identifier not in resolved]
    for offset in range(0, len(missing), 100):
        payload = get_json('https://music.163.com/api/song/enhance/player/url',
                           params={'ids': json.dumps(missing[offset:offset+100]), 'br': 128000})
        for info in payload.get('data', []):
            if info.get('url') and info.get('code') == 200 and not info.get('freeTrialInfo'):
                resolved[info['id']] = info
    (ROOT / 'sources/playable-audio.json').write_text(json.dumps(list(resolved.values()), ensure_ascii=False, indent=2))
    playable = [item for item in candidates if item['id'] in resolved]
    emit('resolved', candidates=len(candidates), full_audio=len(playable), target=args.target)
    manifest_path = ROOT / 'metadata/downloads.json'
    results = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    successful_ids = {item['id'] for item in results if item['status'] == 'downloaded'
                      and (ROOT / item['original']).is_file()}
    remaining = [item for item in playable if item['id'] not in successful_ids]
    for offset in range(0, len(remaining), 4):
        needed = args.target - len(successful_ids)
        if needed <= 0:
            break
        batch = remaining[offset:offset + min(4, needed)]
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(download_one, item, resolved[item['id']]) for item in batch]
            for future in as_completed(futures):
                item = future.result()
                results = [previous for previous in results if previous['id'] != item['id']]
                results.append(item)
                if item['status'] == 'downloaded':
                    successful_ids.add(item['id'])
                results.sort(key=lambda value: value['chart_rank'])
                manifest_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        emit('progress', downloaded=len(successful_ids), target=args.target)
    if successful_ids:
        annotations = get_json('https://music.163.com/api/song/chorus',
                               params={'ids': json.dumps(sorted(successful_ids))})
        if annotations.get('code') == 200:
            (ROOT / 'sources/netease-chorus.json').write_text(
                json.dumps(annotations, ensure_ascii=False, indent=2))
            emit('chorus_annotations', count=len(annotations.get('chorus', [])))
    emit('complete', downloaded=len(successful_ids), target=args.target)
    if len(successful_ids) < args.target:
        raise SystemExit(f'Only {len(successful_ids)} complete songs available; target={args.target}')


if __name__ == '__main__':
    main()
