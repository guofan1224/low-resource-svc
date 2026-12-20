#!/usr/bin/env python3
"""歌库 = the songs the live stream may sing (AI翻唱/歌库/). Nothing gets there automatically.

Usual way (folder review, 11-17):
  run.sh review                      copy every not-yet-reviewed candidate into AI翻唱/待审核/
                                     (loudness-normalized like on stream, with .lrc lyrics next to it)
  … listen, delete the mp3 of every song that should NOT be sung …
  run.sh install --reviewed          install what is left, remember the deleted ones as rejected, empty 待审核/

By hand:
  run.sh library                     list candidates and what is installed
  run.sh install 1 海屿你 ...         install by number or title (loudness-normalized copy + lyrics)
  run.sh install --single 晴天        install a local song from 单曲/晴天/
  run.sh uninstall 海屿你 ...         take songs out of 歌库

Installing is the loudness step of preprocessing: every mp3 in 歌库 is normalized to TARGET_LUFS
(two-pass ffmpeg loudnorm, true peak ≤ TARGET_TP), so the live project plays them as-is.
歌库/results.json and 歌库/歌词.json keep the same shape as 成品 (the playback service reads them).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
from zoneinfo import ZoneInfo

from common import LAB, LIBRARY, OUTPUT, RESULTS, SINGLES, SONGS, load_active_model, save_json

REVIEW = OUTPUT / '待审核'
REVIEW_MANIFEST = REVIEW / '.清单.json'
# Verdicts survive the review folder: {song id: {title, verdict: installed | rejected, at}}
VERDICTS = LIBRARY / '审核记录.json'
REVIEW_NOTE = """待审核：每首都是装进歌库以后直播里放的样子（响度已经统一），旁边的 .lrc 是副歌歌词。
分出了伴奏的歌，这里的 mp3 是「人声 + 伴奏」（直播默认带伴奏唱）；纯人声在 清唱/ 里（控制台切成清唱时就是那样）。
听一遍、看看歌名和歌词，有问题的把外面这层的 mp3 删掉（.lrc、清唱/ 里的删不删都行）。
剩下的就是要装的：运行 bash run.sh install --reviewed。
删掉的会记成「不通过」，下次 run.sh review 不会再拿出来（要重新审加 --all）。
"""

# Her speaking voice (Breeze TTS) measures about -17 ~ -19 LUFS on stream; songs sit at the same level.
TARGET_LUFS = -18.0
TARGET_TP = -1.5
TARGET_LRA = 11.0
# A normalized file further than this from the target is reported (loudnorm falls back to dynamic mode
# when the peak limit makes linear gain impossible, which still lands close).
TOLERANCE_LU = 1.0


def emit(event, **fields):
    print(json.dumps({'event': event, **fields}, ensure_ascii=False), flush=True)


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def run(command):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    return result


def measure(path):
    """Integrated loudness (LUFS) and true peak (dBTP) via ffmpeg ebur128."""
    stderr = run(['ffmpeg', '-hide_banner', '-nostats', '-i', str(path), '-vn',
                  '-af', 'ebur128=peak=true:framelog=quiet', '-f', 'null', '-']).stderr
    summary = stderr[stderr.rfind('Summary'):]
    loud = re.search(r'I:\s+(-?[\d.]+|-inf) LUFS', summary)
    peak = re.search(r'Peak:\s+(-?[\d.]+|-inf) dBFS', summary)
    value = lambda m: None if not m or m.group(1) == '-inf' else float(m.group(1))
    return value(loud), value(peak)


def normalize(source, target, title, lufs=TARGET_LUFS, channels=1):
    """Two-pass loudnorm to lufs (default TARGET_LUFS); returns the measured loudness before/after."""
    target.parent.mkdir(parents=True, exist_ok=True)
    spec = f'I={lufs}:TP={TARGET_TP}:LRA={TARGET_LRA}'
    first = run(['ffmpeg', '-hide_banner', '-nostats', '-i', str(source), '-vn',
                 '-af', f'loudnorm={spec}:print_format=json', '-f', 'null', '-']).stderr
    stats = json.loads(first[first.rfind('{'):first.rfind('}') + 1])
    second = (f"loudnorm={spec}:measured_I={stats['input_i']}:measured_TP={stats['input_tp']}"
              f":measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}"
              f":offset={stats['target_offset']}:linear=true:print_format=json")
    part = target.with_name(f'.{target.name}.part.mp3')
    try:
        result = run(['ffmpeg', '-hide_banner', '-nostats', '-v', 'info', '-y', '-i', str(source), '-vn',
                      '-af', second, '-ar', '44100', '-ac', str(channels), '-c:a', 'libmp3lame', '-b:a', '192k',
                      '-map_metadata', '0', '-metadata', f'title={title}（大肥鱼）', str(part)]).stderr
        mode = json.loads(result[result.rfind('{'):result.rfind('}') + 1]).get('normalization_type')
        run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(part), '-f', 'null', '-'])
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    after, peak = measure(target)
    return {'loudness_source_lufs': float(stats['input_i']), 'loudness_lufs': after,
            'true_peak_dbtp': peak, 'loudness_mode': mode}


# 伴奏（12-01，tools/separate_backing.py）：歌库/伴奏/<同人声文件名>.mp3，0 秒对齐人声 mp3，直播里同时放。
# 音量保持原曲里人声和伴奏的比例（人声已经是 TARGET_LUFS），再压 BACKING_DUCK，让换声的人声在上面；
# 原曲伴奏特别响（DJ / 电音）也不超过 BACKING_MAX，特别轻的不低于 BACKING_MIN。
BACKING_MANIFEST = SONGS / 'metadata/backing.json'
VOCALS_MANIFEST = SONGS / 'metadata/vocals.json'
BACKING_DUCK = 2.0
BACKING_MAX = -20.0
BACKING_MIN = -30.0


def backing_level(entry):
    if entry.get('vocal_lufs') is None or entry.get('backing_lufs') is None:
        return TARGET_LUFS - 4
    gap = entry['vocal_lufs'] - entry['backing_lufs']
    return round(max(BACKING_MIN, min(BACKING_MAX, TARGET_LUFS - gap - BACKING_DUCK)), 1)


def backing_for(song_id):
    """The separated backing of this song if it still matches the current vocal stem, else None."""
    entry = next((r for r in load(BACKING_MANIFEST, []) if str(r['id']) == str(song_id)), None)
    vocal = next((r for r in load(VOCALS_MANIFEST, []) if str(r['id']) == str(song_id)), None)
    if not entry or not vocal or entry['vocal_sha256'] != vocal['format']['sha256'] or not (SONGS / entry['path']).is_file():
        return None
    return entry


def duration(path):
    out = run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(path)]).stdout
    return round(float(out.strip()), 3)


def load(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def candidates(release):
    """Songs that can be installed: the 歌单 batch of the active release plus finished local singles."""
    rows = []
    out = RESULTS / release
    lyrics = {str(row['id']): row for row in load(out / '歌词.json', [])}
    for row in load(out / 'results.json', []):
        rows.append({'row': row, 'folder': out, 'lyrics': lyrics.get(str(row['id'])), 'kind': '歌单'})
    for folder in sorted(SINGLES.glob(f'*/{release}')):
        words = load(folder.parent / '歌词.json', None)
        for row in load(folder / 'results.json', []):
            entry = None
            if words:
                entry = {'id': row['id'], 'title': row['title'], 'artist': words.get('artist', ''),
                         'lrc': '歌词.lrc', 'lines': words['lines'], 'source_lrc': folder.parent / '歌词.lrc'}
            rows.append({'row': row, 'folder': folder, 'lyrics': entry, 'kind': '单曲'})
    return rows


def find(items, query, single):
    pool = [c for c in items if (c['kind'] == '单曲') == single]
    if not single and query.isdigit():
        hits = [c for c in pool if c['row']['number'] == int(query)]
    else:
        hits = [c for c in pool if c['row']['title'] == query] or [c for c in pool if query in c['row']['title']]
    if len(hits) != 1:
        names = '、'.join(c['row']['title'] for c in hits) or '没有'
        raise SystemExit(f'「{query}」对上 {len(hits)} 首（{names}），写完整歌名或编号')
    return hits[0]


class Library:
    def __init__(self):
        if LIBRARY.is_symlink():
            raise SystemExit(f'{LIBRARY} 还是旧的软链接，先 run.sh uninstall --all 改成独立的歌库')
        self.results = load(LIBRARY / 'results.json', [])
        self.lyrics = load(LIBRARY / '歌词.json', [])

    def save(self):
        key = lambda row: (row.get('number', 0), row['title'])
        save_json(LIBRARY / 'results.json', sorted(self.results, key=key))
        save_json(LIBRARY / '歌词.json', sorted(self.lyrics, key=key))
        lines = ['#EXTM3U']
        for row in sorted(self.results, key=key):
            lines += [f"#EXTINF:{row['output_seconds']:.3f},{row['title']}（大肥鱼）", row['mp3']]
        (LIBRARY / '播放列表.m3u8').write_text('\n'.join(lines) + '\n')

    def installed(self, song_id):
        return any(str(row['id']) == str(song_id) for row in self.results)

    def install(self, item):
        row, folder = item['row'], item['folder']
        source = folder / row['mp3']
        name = Path(row['mp3']).name
        target = LIBRARY / 'mp3' / name
        if any(Path(r['mp3']).name == name and str(r['id']) != str(row['id']) for r in self.results):
            raise SystemExit(f'歌库里已经有同名文件 {name}')
        level = normalize(source, target, row['title'])
        installed = {'id': row['id'], 'number': row.get('number', 0), 'title': row['title'],
                     'original_artist': row.get('original_artist', ''), 'mp3': f'mp3/{name}',
                     'output_seconds': duration(target), 'release': row.get('release'),
                     'source': str(source.relative_to(LAB)), **level,
                     'target_lufs': TARGET_LUFS, 'installed_at': now()}
        old = next((r for r in self.results if str(r['id']) == str(row['id'])), None)
        if old and old.get('backing'):
            (LIBRARY / old['backing']).unlink(missing_ok=True)
        self.results = [r for r in self.results if str(r['id']) != str(row['id'])] + [installed]
        self.attach_backing(installed)
        self.lyrics = [r for r in self.lyrics if str(r['id']) != str(row['id'])]
        words = item['lyrics']
        if words:
            lrc_source = words.get('source_lrc') or folder / words['lrc']
            lrc = Path('歌词') / f'{Path(name).stem}.lrc'
            if Path(lrc_source).exists():
                (LIBRARY / lrc).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(lrc_source, LIBRARY / lrc)
            entry = {k: v for k, v in words.items() if k != 'source_lrc'}
            self.lyrics.append({**entry, 'number': installed['number'], 'mp3': installed['mp3'], 'lrc': str(lrc)})
        self.save()
        off = level['loudness_lufs'] is None or abs(level['loudness_lufs'] - TARGET_LUFS) > TOLERANCE_LU
        emit('installed', title=row['title'], seconds=installed['output_seconds'],
             loudness_before=round(level['loudness_source_lufs'], 1),
             loudness=None if level['loudness_lufs'] is None else round(level['loudness_lufs'], 1),
             lyrics=len(words['lines']) if words else 0, **({'warning': '响度没到目标，听一下'} if off else {}))

    def attach_backing(self, installed, force=False):
        """Copy the song's backing into 伴奏/ (level: backing_level); no backing made yet → leave the row without one."""
        entry = backing_for(installed['id'])
        if not entry:
            return False
        if not force and installed.get('backing_sha256') == entry['sha256'] and (LIBRARY / installed.get('backing', '-')).is_file():
            return False
        name = Path(installed['mp3']).name
        lufs = backing_level(entry)
        level = normalize(SONGS / entry['path'], LIBRARY / '伴奏' / name, f"{installed['title']}（伴奏）", lufs=lufs, channels=2)
        seconds = duration(LIBRARY / '伴奏' / name)
        if abs(seconds - installed['output_seconds']) > 0.1:
            emit('backing_warning', title=installed['title'], vocal=installed['output_seconds'], backing=seconds,
                 hint='伴奏和人声长度对不上，可能不同步')
        installed.update(backing=f'伴奏/{name}', backing_sha256=entry['sha256'], backing_target_lufs=lufs,
                         backing_lufs=level['loudness_lufs'])
        emit('backing', title=installed['title'], lufs=level['loudness_lufs'], target=lufs,
             original_gap=None if entry.get('vocal_lufs') is None else round(entry['vocal_lufs'] - entry['backing_lufs'], 1))
        return True

    def install_backings(self, force=False):
        """Add / refresh the backing of every installed song (after run.sh backing --library)."""
        changed = [row['title'] for row in self.results if self.attach_backing(row, force)]
        self.save()
        missing = [row['title'] for row in self.results if not row.get('backing')]
        emit('backings', added=len(changed), with_backing=len(self.results) - len(missing), without=missing)

    def uninstall(self, song_id):
        row = next(r for r in self.results if str(r['id']) == str(song_id))
        (LIBRARY / row['mp3']).unlink(missing_ok=True)
        if row.get('backing'):
            (LIBRARY / row['backing']).unlink(missing_ok=True)
        for words in [w for w in self.lyrics if str(w['id']) == str(song_id)]:
            (LIBRARY / words['lrc']).unlink(missing_ok=True)
        self.results = [r for r in self.results if str(r['id']) != str(song_id)]
        self.lyrics = [w for w in self.lyrics if str(w['id']) != str(song_id)]
        self.save()
        emit('uninstalled', title=row['title'])


def reset_library():
    """Turn the old 歌库 → 成品 symlink (or a filled 歌库) into an empty, independent folder."""
    if LIBRARY.is_symlink():
        LIBRARY.unlink()
    elif LIBRARY.exists():
        for name in ('mp3', '歌词', '伴奏'):
            shutil.rmtree(LIBRARY / name, ignore_errors=True)
    LIBRARY.mkdir(exist_ok=True)
    (LIBRARY / 'mp3').mkdir(exist_ok=True)
    save_json(LIBRARY / 'results.json', [])
    save_json(LIBRARY / '歌词.json', [])
    (LIBRARY / '播放列表.m3u8').write_text('#EXTM3U\n')
    emit('library_empty', path=str(LIBRARY))


def mix_review(vocal, backing, target, title):
    """待审核里的「人声 + 伴奏」：伴奏按 backing_level 统一音量（和装进歌库一样），再和已统一的人声叠在一起。"""
    under = REVIEW / f'.{target.stem}.backing.mp3'
    try:
        normalize(SONGS / backing['path'], under, title, lufs=backing_level(backing), channels=2)
        run(['ffmpeg', '-v', 'error', '-y', '-i', str(vocal), '-i', str(under), '-filter_complex',
             '[0:a]aformat=channel_layouts=stereo[v];[v][1:a]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.89',
             '-ar', '44100', '-c:a', 'libmp3lame', '-b:a', '192k', '-metadata', f'title={title}（大肥鱼·带伴奏）', str(target)])
    finally:
        under.unlink(missing_ok=True)


def review_name(item):
    row = item['row']
    stem = f"{row['number']:02d}_{row['title']}" if item['kind'] == '歌单' else f"单曲_{row['title']}"
    return stem.replace('/', '_')


def review(items, everything=False):
    """Put every candidate that is not installed and not rejected into 待审核/ for listening."""
    if REVIEW_MANIFEST.exists() and any(REVIEW.glob('*.mp3')):
        raise SystemExit(f'{REVIEW} 里还有上一批没装：先 run.sh install --reviewed，或者把文件夹删掉')
    shutil.rmtree(REVIEW, ignore_errors=True)
    REVIEW.mkdir(parents=True)
    installed = {str(r['id']) for r in load(LIBRARY / 'results.json', [])}
    verdicts = load(VERDICTS, {})
    manifest = {}
    for item in items:
        song_id = str(item['row']['id'])
        if song_id in installed or (not everything and verdicts.get(song_id, {}).get('verdict') == 'rejected'):
            continue
        name = review_name(item)
        backing = backing_for(song_id) if item['kind'] == '歌单' else None
        if backing:
            # 12-01：外面放「人声 + 伴奏」（和直播里一样的两个音量混起来），纯人声放 清唱/
            vocal = REVIEW / '清唱' / f'{name}.mp3'
            level = normalize(item['folder'] / item['row']['mp3'], vocal, item['row']['title'])
            mix_review(vocal, backing, REVIEW / f'{name}.mp3', item['row']['title'])
        else:
            level = normalize(item['folder'] / item['row']['mp3'], REVIEW / f'{name}.mp3', item['row']['title'])
        words = item['lyrics']
        if words:
            lrc = Path(words.get('source_lrc') or item['folder'] / words['lrc'])
            if lrc.exists():
                shutil.copy2(lrc, REVIEW / f'{name}.lrc')
        manifest[f'{name}.mp3'] = {'id': item['row']['id'], 'title': item['row']['title'], 'kind': item['kind']}
        emit('review', file=f'{name}.mp3', loudness_before=round(level['loudness_source_lufs'], 1), backing=bool(backing))
    save_json(REVIEW_MANIFEST, manifest)
    (REVIEW / '说明.txt').write_text(REVIEW_NOTE)
    emit('review_ready', folder=str(REVIEW), songs=len(manifest))


def install_reviewed(items):
    manifest = load(REVIEW_MANIFEST, None)
    if manifest is None:
        raise SystemExit(f'没有 {REVIEW_MANIFEST}：先 run.sh review')
    by_id = {str(item['row']['id']): item for item in items}
    kept = [entry for name, entry in manifest.items() if (REVIEW / name).exists()]
    rejected = [entry for name, entry in manifest.items() if not (REVIEW / name).exists()]
    strangers = sorted(p.name for p in REVIEW.glob('*.mp3') if p.name not in manifest)
    if strangers:
        raise SystemExit(f'待审核里有不认识的 mp3（改过名？）：{"、".join(strangers)}')
    missing = [e['title'] for e in kept if str(e['id']) not in by_id]
    if missing:
        raise SystemExit(f'成品里找不到：{"、".join(missing)}（换过模型？重新 run.sh review）')
    library = Library()
    for entry in kept:
        library.install(by_id[str(entry['id'])])
    verdicts = load(VERDICTS, {})
    for verdict, entries in (('installed', kept), ('rejected', rejected)):
        for entry in entries:
            verdicts[str(entry['id'])] = {'title': entry['title'], 'verdict': verdict, 'at': now()}
    save_json(VERDICTS, verdicts)
    shutil.rmtree(REVIEW)
    emit('reviewed', installed=[e['title'] for e in kept], rejected=[e['title'] for e in rejected],
         library=len(library.results))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['library', 'review', 'install', 'uninstall', 'backing-install'])
    parser.add_argument('songs', nargs='*', help='编号或歌名')
    parser.add_argument('--single', action='store_true', help='歌名指的是 单曲/<歌名>/ 里的本地歌')
    parser.add_argument('--all', action='store_true', help='uninstall --all：清空歌库；review --all：不通过的也拿出来重审；backing-install --all：伴奏全部重新装')
    parser.add_argument('--reviewed', action='store_true', help='install --reviewed：装 待审核/ 里剩下的')
    args = parser.parse_args()
    if shutil.which('ffmpeg') is None or shutil.which('ffprobe') is None:
        raise SystemExit('ffmpeg / ffprobe missing from PATH')
    release = load_active_model()['release']
    if args.command == 'uninstall' and args.all:
        reset_library()
        return
    if args.command == 'backing-install':
        Library().install_backings(args.all)
        return
    items = candidates(release)
    if args.command == 'review':
        review(items, args.all)
        return
    if args.command == 'install' and args.reviewed:
        install_reviewed(items)
        return
    if args.command == 'library':
        library = load(LIBRARY / 'results.json', []) if not LIBRARY.is_symlink() else []
        ids = {str(r['id']) for r in library}
        for c in items:
            row = c['row']
            verdict = load(VERDICTS, {}).get(str(row['id']), {}).get('verdict')
            mark = '✅' if str(row['id']) in ids else '❌' if verdict == 'rejected' else '  '
            number = f"{row['number']:02d}" if c['kind'] == '歌单' else '单曲'
            print(f"{mark} {number}  {row['title']}  {row['output_seconds']:.0f}s  {c['folder'] / row['mp3']}")
        print(f'\n歌库 {len(ids)} 首 / 候选 {len(items)} 首（模型 {release}）。试听上面的 mp3，确认后 run.sh install <编号或歌名>')
        return
    if not args.songs:
        parser.error('写上编号或歌名')
    library = Library()
    for query in args.songs:
        if args.command == 'install':
            library.install(find(items, query, args.single))
        else:
            hits = [r for r in library.results if (query.isdigit() and r.get('number') == int(query)) or r['title'] == query]
            if len(hits) != 1:
                raise SystemExit(f'歌库里「{query}」对上 {len(hits)} 首')
            library.uninstall(hits[0]['id'])


if __name__ == '__main__':
    main()
