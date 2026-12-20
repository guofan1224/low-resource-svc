#!/usr/bin/env python3
"""Validate the actual audio files and create a portable listening package."""
import hashlib
import json
import shutil
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np

from common import CACHE, ENGINE, SONGS as ROOT


def clock(seconds):
    return f'{int(seconds)//60:02d}:{seconds % 60:06.3f}'


def main():
    items = json.loads((ROOT / 'metadata/collection.json').read_text())
    downloads = json.loads((ROOT / 'metadata/downloads.json').read_text())
    assert len(items) == 50, f'Expected 50 clips, found {len(items)}'
    assert len({item['id'] for item in items}) == 50
    expected_paths = {str(ROOT / item['chorus']['path']) for item in items}
    actual_paths = {str(path) for path in (ROOT / 'chorus').glob('*.mp3')}
    assert actual_paths == expected_paths, 'Unexpected or missing final files'
    levels = []
    for item in items:
        clip = item['chorus']
        path = ROOT / clip['path']
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == clip['sha256']
        assert clip['start'] <= clip['platform_start']
        assert clip['end'] >= clip['platform_end']
        assert clip['end'] <= item['audio']['duration']
        result = subprocess.run([shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg', '-v', 'error', '-xerror',
                                 '-i', str(path), '-ac', '1', '-ar', '8000',
                                 '-f', 'f32le', '-'], capture_output=True, check=True)
        assert not result.stderr, f'Audio decoder reported an error: {path.name}'
        audio = np.frombuffer(result.stdout, dtype='<f4')
        rms = float(np.sqrt(np.mean(audio ** 2)))
        peak = float(np.max(np.abs(audio)))
        assert rms > 0.005 and peak > 0.03, f'Unexpectedly quiet clip: {path.name}'
        assert abs(len(audio)/8000 - clip['duration']) < 0.15
        levels.append({'id': item['id'], 'rms_dbfs': round(20*np.log10(rms), 2),
                       'peak': round(peak, 5), 'decoded_seconds': len(audio)/8000})
    total_seconds = sum(item['chorus']['duration'] for item in items)
    total_bytes = sum(item['chorus']['bytes'] for item in items)
    originals = [item for item in downloads if item['status'] == 'downloaded']
    source_charts = '、'.join(sorted({item['chart'] for item in items}))
    summary = {'collected_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
               'source_chart': source_charts, 'chart_date': '2026-11-16',
               'proxy': 'http://127.0.0.1:7890', 'original_count': len(originals),
               'clip_count': len(items), 'clip_total_seconds': round(total_seconds, 3),
               'clip_total_bytes': total_bytes,
               'clip_min_seconds': min(item['chorus']['duration'] for item in items),
               'clip_max_seconds': max(item['chorus']['duration'] for item in items),
               'codec': 'MP3', 'bitrate': 192000, 'sample_rate': 44100,
               'timing_source': 'NetEase /api/song/chorus, same recording ID as downloaded audio',
               'audio_validation': '50/50 complete decodes, duration, hash, uniqueness and level checks passed',
               'human_listened': False, 'audio_levels': levels}
    (ROOT / 'metadata/validation.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    table = ['| 序号 | 歌曲 | 歌手 | 时长 | 原曲截取区间 | 榜单 / 排名 | 来源 |',
             '|---:|---|---|---:|---|---:|---|']
    playlist = ['#EXTM3U']
    for item in items:
        clip = item['chorus']
        link = quote(clip['path'])
        table.append(f"| {clip['number']:02d} | [{item['title']}]({link}) | {item['artist']} | "
                     f"{clip['duration']:.2f} 秒 | {clock(clip['start'])}–{clock(clip['end'])} | "
                     f"{item['chart'].replace('网易云音乐', '')} / {item['chart_rank']} | [原曲]({item['source_page']}) |")
        playlist.extend([f"#EXTINF:{clip['duration']:.3f},{item['title']} - {item['artist']}", clip['path']])
    readme = f'''# 热门歌曲副歌 50 条

收集日期：2026-11-16（Asia/Shanghai）。来源：{source_charts}；实际下载和后续网络请求使用本地代理 `127.0.0.1:7890`。

共有 **50 条 MP3 副歌片段**，合计 **{total_seconds/60:.1f} 分钟**，音频约 **{total_bytes/1024/1024:.1f} MiB**。单条 {summary['clip_min_seconds']:.1f}–{summary['clip_max_seconds']:.1f} 秒，以平台标注的完整高潮段落为准。

- `chorus/`：最终副歌音频，按清单编号；原曲混音，192 kbps MP3、44.1 kHz。
- `播放列表.m3u8`：可用支持 M3U 的播放器连续播放。
- `originals/`：{len(originals)} 首完整源歌曲，大部分为 320 kbps；另保留 {len(originals)-len(items)} 首未纳入最终清单的候选。
- `metadata/collection.json`：每条的歌曲 ID、录音版本、来源、原曲时长、裁剪时间和校验信息。
- `sources/`：热歌榜、可播放音源和副歌时间标注快照。
- `scripts/`：收集、切分和验证脚本；独立 Python 环境为 `.venv/`。

副歌位置采用来源平台 `/api/song/chorus` 返回的同一歌曲 ID 标注，附近有歌词时间戳时向外对齐，并保留少量起音和尾音。所有 50 条已通过完整解码、时长、重复文件、哈希及音量检查。尚未逐条人工听审，平台标注不等于主观选段评价。

本批完整音频可从网易云公开播放器接口获取，因此实际下载使用直接接口；musicdl、yt-dlp、pychorus 已在独立环境准备，作为复用及备用工具。当前最终切分使用平台标注和 FFmpeg。

## 试听清单

''' + '\n'.join(table) + '''

## 复用

在本目录执行：

```bash
bash run.sh download --target 53
bash run.sh cut --target 50
bash run.sh catalog
```

副歌标注快照保存在 `sources/netease-chorus.json`；重新收集其他歌曲时应重新查询对应歌曲 ID，不能套用已有时间。下载地址可能过期，应重新解析。
'''
    (ROOT / 'catalog.md').write_text(readme)
    (ROOT / '播放列表.m3u8').write_text('\n'.join(playlist)+'\n', encoding='utf-8')
    (ROOT / 'packages').mkdir(exist_ok=True)
    archive = ROOT / 'packages/副歌50首.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as package:
        package.write(ROOT / 'catalog.md', 'README.md')
        package.write(ROOT / '播放列表.m3u8', '播放列表.m3u8')
        for item in items:
            package.write(ROOT / item['chorus']['path'], item['chorus']['path'])
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None
        assert sum(name.endswith('.mp3') for name in package.namelist()) == 50
    # Discard only the earlier generated trial cuts after the verified final set exists.
    drafts = ROOT / 'metadata/algorithm-draft-audio'
    if drafts.is_dir():
        shutil.rmtree(drafts)
    print(json.dumps({key: value for key, value in summary.items() if key != 'audio_levels'},
                     ensure_ascii=False, indent=2))
    print('ZIP', archive, archive.stat().st_size)


if __name__ == '__main__':
    main()
