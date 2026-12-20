#!/usr/bin/env python3
"""观众点歌：按清单下载指定的网易云歌曲进歌单，不够再从榜单补，然后接 cut → separate → convert → lyrics。

清单 JSON：[{"id": 网易云歌曲ID, "title": "雨爱", "artist": "杨丞琳", "requested_by": ["某某"], "note": "..."}]
（ID 先用 `run.sh request --search "雨爱 杨丞琳"` 找，挑完整能放的那条）

  run.sh request --search "雨爱 杨丞琳" "父亲 筷子兄弟"    # 搜索：列出前 8 条、标出能完整下载的
  run.sh request --list 点歌.json --fill-to 50              # 下载清单里的歌，不够 50 首从抖音榜/热歌榜补
之后照常：run.sh cut --target <歌单总数> → pipeline --numbers 新编号 → review
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from collect import ROOT, download_one, eligible, emit, get_json
from common import LIBRARY, save_json

# 网易云榜单：抖音排行榜先补（观众主要在抖音），再热歌榜
CHARTS = {2250011882: '网易云音乐抖音排行榜', 3778678: '网易云音乐热歌榜'}
MANIFEST = ROOT / 'metadata/downloads.json'
CHORUS = ROOT / 'sources/netease-chorus.json'


def title_key(name):
    return re.sub(r'[（(\[【].*', '', name).replace(' ', '').strip().lower()


def playable(ids):
    """id -> player info for recordings that can be downloaded in full (no VIP trial clip)."""
    resolved = {}
    for bitrate in (320000, 128000):
        missing = [i for i in ids if i not in resolved]
        for offset in range(0, len(missing), 100):
            payload = get_json('https://music.163.com/api/song/enhance/player/url',
                               params={'ids': json.dumps(missing[offset:offset + 100]), 'br': bitrate})
            for info in payload.get('data', []):
                if info.get('url') and info.get('code') == 200 and not info.get('freeTrialInfo'):
                    resolved[info['id']] = info
    return resolved


def details(ids):
    rows = {}
    for offset in range(0, len(ids), 50):
        payload = get_json('https://music.163.com/api/song/detail',
                           params={'ids': json.dumps(ids[offset:offset + 50])})
        for song in payload.get('songs', []):
            rows[song['id']] = song
    return rows


def normalize(song):
    """cloudsearch / song detail v3 use ar/al/dt; the rest of the pipeline expects artists/album/duration."""
    song = dict(song)
    song.setdefault('artists', song.get('ar', []))
    song.setdefault('album', song.get('al', {}))
    song.setdefault('duration', song.get('dt', 0))
    return song


def search(queries, pause):
    for query in queries:
        # cloudsearch 比 search/get/web 限流松（11-18 后者连搜 10 次就 405「操作频繁」）
        songs = get_json('https://music.163.com/api/cloudsearch/pc',
                         params={'s': query, 'type': 1, 'limit': 8}).get('result', {}).get('songs') or []
        songs = [normalize(s) for s in songs]
        full = playable([s['id'] for s in songs]) if songs else {}
        print(f'## {query}' + ('' if songs else '  （没搜到，可能被限流，过一会再搜）'))
        for s in songs:
            mark = '✅' if s['id'] in full else '  '
            print(f"   {mark} {s['id']} {s['name']} - {', '.join(a['name'] for a in s['artists'])} "
                  f"{round(s['duration'] / 1000)}s", flush=True)
        time.sleep(pause)


def candidate(song, chart, rank, order, **extra):
    return {'id': song['id'], 'title': song['name'],
            'artist': ', '.join(a['name'] for a in song['artists']),
            'album': (song.get('album') or {}).get('name', ''), 'chart': chart, 'chart_rank': rank,
            'order': order, 'source_page': f"https://music.163.com/song?id={song['id']}",
            'expected_duration': song['duration'] / 1000, **extra}


def save(results, item):
    results[:] = [row for row in results if row['id'] != item['id']] + [item]
    save_json(MANIFEST, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--search', nargs='+', metavar='关键词', help='只搜索，不下载')
    parser.add_argument('--pause', type=float, default=8, help='搜索间隔秒数（网易云连搜 10 次左右会限流）')
    parser.add_argument('--list', type=Path, help='点歌清单 JSON')
    parser.add_argument('--fill-to', type=int, default=0,
                        help='这一批（清单 + 补的）凑够多少首下载成功的，不够从榜单补')
    args = parser.parse_args()
    if args.search:
        search(args.search, args.pause)
        return
    if not args.list:
        parser.error('需要 --list 或 --search')
    requests = json.loads(args.list.read_text())
    results = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []
    have = {row['id'] for row in results if row['status'] == 'downloaded' and (ROOT / row['original']).is_file()}
    exclusions = ROOT / 'metadata/exclusions.json'
    excluded = {row['id'] for row in json.loads(exclusions.read_text())} if exclusions.exists() else set()
    verdicts = LIBRARY / '审核记录.json'
    rejected_titles = {title_key(v['title']) for v in (json.loads(verdicts.read_text()).values() if verdicts.exists() else [])
                       if v.get('verdict') == 'rejected'}
    known_titles = {title_key(row['title']) for row in results if row['status'] == 'downloaded'}
    batch_ok = set()

    ids = [int(r['id']) for r in requests]
    info, meta = playable(ids), details(ids)
    for order, request in enumerate(requests, 1):
        song_id = int(request['id'])
        if song_id in have:
            batch_ok.add(song_id)
            emit('already_downloaded', title=request.get('title'), id=song_id)
            continue
        if song_id not in meta or song_id not in info:
            emit('failed', title=request.get('title'), id=song_id,
                 error='网易云没有这首或不能完整下载（VIP/试听）')
            continue
        row = candidate(meta[song_id], '观众点歌', 900 + order, order,
                        requested_by=request.get('requested_by', []), request_note=request.get('note', ''))
        # 歌名用清单里的干净叫法（直播按歌名匹配弹幕点歌：「父亲〈cover筷子兄弟〉」观众点不到），网易云原名留在 source_title
        if request.get('title') and request['title'] != row['title']:
            row.update(source_title=row['title'], title=request['title'])
        item = download_one(row, info[song_id])
        save(results, item)
        if item['status'] == 'downloaded':
            batch_ok.add(song_id)
            known_titles.add(title_key(item['title']))
    emit('requests_done', downloaded=len(batch_ok), requested=len(requests))

    order = 500
    for chart_id, chart_name in CHARTS.items():
        if len(batch_ok) >= args.fill_to:
            break
        chart = get_json('https://music.163.com/api/playlist/detail', params={'id': chart_id})
        tracks = chart['result']['tracks']
        pool = [(rank, t) for rank, t in enumerate(tracks, 1)
                if t['id'] not in have and t['id'] not in excluded and eligible(t)
                and title_key(t['name']) not in known_titles and title_key(t['name']) not in rejected_titles]
        full = playable([t['id'] for _, t in pool])
        for rank, track in pool:
            if len(batch_ok) >= args.fill_to:
                break
            if track['id'] not in full or title_key(track['name']) in known_titles:
                continue
            order += 1
            item = download_one(candidate(track, chart_name, rank, order,
                                          chart_updated_ms=chart['result'].get('updateTime')), full[track['id']])
            save(results, item)
            if item['status'] == 'downloaded':
                batch_ok.add(track['id'])
                known_titles.add(title_key(item['title']))
        emit('fill_progress', chart=chart_name, downloaded=len(batch_ok), target=args.fill_to)

    # 副歌标注：新下的合并进 netease-chorus.json（老的不动）
    annotations = json.loads(CHORUS.read_text()) if CHORUS.exists() else {'code': 200, 'chorus': []}
    known = {row['id'] for row in annotations.get('chorus', [])}
    fresh = sorted(i for i in batch_ok if i not in known)
    for offset in range(0, len(fresh), 50):
        payload = get_json('https://music.163.com/api/song/chorus',
                           params={'ids': json.dumps(fresh[offset:offset + 50])})
        if payload.get('code') == 200:
            annotations.setdefault('chorus', []).extend(payload.get('chorus', []))
    save_json(CHORUS, annotations)
    emit('complete', downloaded=len(batch_ok), target=args.fill_to,
         chorus_annotations=len([r for r in annotations['chorus'] if r['id'] in batch_ok]))


if __name__ == '__main__':
    main()
