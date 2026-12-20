#!/usr/bin/env python3
"""扫直播日志里观众点歌的弹幕（livelogs/<日期>/*.jsonl），标出歌库里已经有的。

  run.sh danmaku                 # 最近 2 天（今天 + 昨天）
  run.sh danmaku --days 3
  run.sh danmaku --since 2026-11-16

输出每条：时间 平台 观众 | 弹幕  [✅ 歌库已有：<歌名>] / [❌ 审核没过：<歌名>]
哪条是真点歌、点的是哪首要自己判断（「唱歌不算摸鱼啊」「别唱了」也会被扫出来）。
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
import re

from common import LAB, LIBRARY

# 日志目录：LIVELOGS_DIR，默认项目上级目录的 livelogs/。
LIVELOGS = Path(os.environ.get('LIVELOGS_DIR', LAB.parent / 'livelogs'))
WORDS = re.compile(r'点歌|唱|来首|来一首|《|听歌|放首|歌')
PORTS = {8787: '抖音', 8788: 'B站'}


def fold(text):
    return re.sub(r'[^\w㐀-鿿]', '', text).lower()


def aliases(title):
    """Main title without brackets, plus bracket contents (same rule as the playback service)."""
    inner = re.findall(r'[（(]([^）)]*)[）)]', title)
    main = re.sub(r'[（(][^）)]*[）)]', '', title)
    return [a for a in {fold(main), *(fold(i) for i in inner)} if len(a) >= 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--days', type=int, default=2, help='最近几天（含今天），默认 2')
    parser.add_argument('--since', help='从这天起（YYYY-MM-DD），优先于 --days')
    args = parser.parse_args()
    since = date.fromisoformat(args.since) if args.since else date.today() - timedelta(days=args.days - 1)
    known = []
    for row in json.loads((LIBRARY / 'results.json').read_text()) if (LIBRARY / 'results.json').exists() else []:
        known.append(('✅ 歌库已有', row['title'], aliases(row['title'])))
    verdicts = LIBRARY / '审核记录.json'
    for row in (json.loads(verdicts.read_text()).values() if verdicts.exists() else []):
        if row.get('verdict') == 'rejected':
            known.append(('❌ 审核没过', row['title'], aliases(row['title'])))
    folders = sorted(p for p in LIVELOGS.iterdir() if p.is_dir() and re.fullmatch(r'\d{4}-\d{2}-\d{2}', p.name)
                     and date.fromisoformat(p.name) >= since)
    count = 0
    for folder in folders:
        for log in sorted(folder.glob('*.jsonl')):
            platform = '?'
            with log.open() as handle:
                for line in handle:
                    if '"type":"begin"' in line:
                        platform = PORTS.get(json.loads(line).get('port'), '?')
                        continue
                    if '"kind":"danmaku"' not in line:
                        continue
                    record = json.loads(line)
                    event = record.get('event') or {}
                    text = event.get('text') or ''
                    if record.get('type') != 'event' or not WORDS.search(text):
                        continue
                    stamp = datetime.fromtimestamp(event.get('time', record['t']) / 1000).strftime('%m-%d %H:%M')
                    folded = fold(text)
                    hits = sorted({f'{tag}：{title}' for tag, title, names in known
                                   if any(name in folded for name in names if len(name) >= 3 or f'《{name}》' in text
                                          or any(f'{k}{name}' in folded for k in ('唱', '点', '首', '听')))})
                    mark = f"  [{' / '.join(hits)}]" if hits else ''
                    print(f"{stamp} {platform} {event.get('user')} | {text}{mark}")
                    count += 1
    print(f'\n共 {count} 条（{since} 起，{len(folders)} 天的日志）')


if __name__ == '__main__':
    main()
