#!/usr/bin/env python3
"""从 results/records/ 的真实运行记录汇总技术报告用的统计量（只用标准库，任何 python3 都能跑）。

输入：results/records/*.json —— 系统实际运行产生的记录（已去除用户身份信息与临时下载链接）。
输出：results/tables/summary.json（全部数字）和 results/tables/*.md（报告里的表）。

  python3 analysis/summarize_results.py
"""
from __future__ import annotations

import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / 'results/records'
OUT = ROOT / 'results/tables'

# 五轮数据迭代：按歌单编号划分（见 collection.json 的 retrieved_at 与项目日志）
BATCHES = [
    ('R1', '热门榜单（未筛选）', 1, 50, '2026-11-16'),
    ('R2', '用户请求（未筛选）', 51, 100, '2026-11-18'),
    ('R3', '用户请求+经典曲目（规则筛选）', 101, 136, '2026-11-21'),
    ('R4', '用户请求+风格相似推荐', 137, 173, '2026-11-30'),
    ('R5', '用户请求（完整筛选规范）', 174, 194, '2026-12-08'),
]


def wilson(k, n, z=1.959964):
    """95% Wilson score interval for a binomial proportion."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(centre - half, 3), round(centre + half, 3)


def fisher_two_sided(a, b, c, d):
    """Fisher exact test for [[a, b], [c, d]] (two-sided, sum of tables no more likely than observed)."""
    r1, c1, n = a + b, a + c, a + b + c + d
    prob = lambda x: math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)
    observed = prob(a)
    return sum(prob(x) for x in range(max(0, r1 - (n - c1)), min(r1, c1) + 1) if prob(x) <= observed * (1 + 1e-9))


def chi2_independence(rows):
    """Pearson chi-square for a k x 2 table; p-value in closed form for even df."""
    total = sum(a + b for a, b in rows)
    col = [sum(r[0] for r in rows), sum(r[1] for r in rows)]
    stat = sum((obs - (a + b) * col[j] / total) ** 2 / ((a + b) * col[j] / total)
               for a, b in rows for j, obs in enumerate((a, b)))
    df = len(rows) - 1
    assert df % 2 == 0
    p = math.exp(-stat / 2) * sum((stat / 2) ** k / math.factorial(k) for k in range(df // 2))
    return round(stat, 2), df, p


def load(name):
    return json.loads((REC / name).read_text())


def q(values, p):
    """Linear-interpolated percentile (p in 0..100)."""
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def describe(values, digits=2):
    return {'n': len(values), 'mean': round(st.mean(values), digits), 'std': round(st.pstdev(values), digits),
            'min': round(min(values), digits), 'p25': round(q(values, 25), digits),
            'median': round(st.median(values), digits), 'p75': round(q(values, 75), digits),
            'max': round(max(values), digits), 'sum': round(sum(values), digits)}


def batch_of(number):
    return next(b[0] for b in BATCHES if b[2] <= number <= b[3])


def md_table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' for _ in header) + '|']
    lines += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(lines) + '\n'


def main():
    collection, vocals = load('collection.json'), load('vocals.json')
    conversion, backing = load('conversion-results.json'), load('backing.json')
    library, verdicts = load('library-results.json'), load('review-verdicts.json')
    model = json.loads((ROOT / 'models/dafeiyu-v2-a100-40k_30e_2490s/model-card.json').read_text())
    s = {}

    # ---------- 测试数据（待转换歌曲） ----------
    s['collection'] = {
        'songs_collected': len(collection),
        'songs_converted': len(conversion),
        'not_converted_numbers': sorted({c['chorus']['number'] for c in collection} - {r['number'] for r in conversion}),
        'sources': dict(Counter(c['chart'] for c in collection)),
        'original_seconds': describe([c['audio']['duration'] for c in collection]),
        'chorus_method': dict(Counter(c['chorus']['method'] for c in collection)),
        'chorus_snap_adjusted': sum(1 for c in collection if c['chorus'].get('snap')),
        'chorus_with_platform_annotation': sum(1 for c in collection if 'platform_start' in c['chorus']),
    }
    snapped = [c['chorus'] for c in collection if c['chorus'].get('platform_start') is not None
               and c['chorus']['method'].startswith('NetEase')]
    s['collection']['snap_start_shift_seconds'] = describe(
        [abs(c['start'] + 0.25 - c['platform_start']) for c in snapped])
    s['collection']['snap_end_shift_seconds'] = describe(
        [abs(c['end'] + 0.1 - c['platform_end']) for c in snapped])
    s['collection']['snap_note_kinds'] = dict(Counter(
        kind for c in snapped for kind in ('start moved back', 'start moved forward', 'end moved forward', 'end moved back')
        if kind in (c.get('snap') or '')))

    # ---------- 人声分离 ----------
    vocal_len = [v['vocal_end'] - v['vocal_start'] for v in vocals]
    s['separation'] = {
        'clips': len(vocals),
        'devices': dict(Counter(v['device'] for v in vocals)),
        'vocal_seconds': describe(vocal_len),
        'processing_seconds': describe([v['processing_seconds'] for v in vocals]),
        # 分离输入 = 片段 + 前后各 2 s 上下文
        'rtf_vs_clip': describe([v['processing_seconds'] / (v['source_end'] - v['source_start']) for v in vocals], 3),
        'tail_trimmed_clips': sum(1 for v in vocals if v['trimmed_tail_seconds'] > 0),
        'tail_trimmed_seconds': describe([v['trimmed_tail_seconds'] for v in vocals if v['trimmed_tail_seconds'] > 0]),
        'start_shifted_clips': sum(1 for v in vocals if abs(v['vocal_start'] - v['source_start']) > 1e-3),
        'start_shift_seconds': describe([v['vocal_start'] - v['source_start'] for v in vocals
                                         if abs(v['vocal_start'] - v['source_start']) > 1e-3], 3),
        'edge_singing_flags': sum(1 for v in vocals if max(v['edge_levels'].values()) > 0.35),
        'vocal_rms_dbfs': describe([v['format']['rms_dbfs'] for v in vocals]),
        'format_ok': sum(1 for v in vocals if v['format']['decode_ok'] and v['format']['sample_rate'] == 44100
                         and v['format']['channels'] == 1),
    }

    # ---------- RVC 换声 ----------
    rtf = [r['conversion_seconds'] / r['source_seconds'] for r in conversion]
    s['conversion'] = {
        'clips': len(conversion),
        'devices': dict(Counter(r['device'] for r in conversion)),
        'parameters': conversion[0]['parameters'],
        'same_signature': len({json.dumps(r['signature'], sort_keys=True) for r in conversion}) == 1,
        'source_seconds': describe([r['source_seconds'] for r in conversion]),
        'conversion_seconds': describe([r['conversion_seconds'] for r in conversion]),
        'total_processing_seconds': describe([r['total_processing_seconds'] for r in conversion]),
        'rtf': describe(rtf, 3),
        'speedup_x': round(sum(r['source_seconds'] for r in conversion) / sum(r['conversion_seconds'] for r in conversion), 2),
        'raw_minus_padded_input_ms': describe([(r['raw_output_seconds'] - r['source_seconds'] - r['tail_input_padding_seconds']) * 1000
                                               for r in conversion]),
        'output_minus_input_ms': describe([(r['output_seconds'] - r['source_seconds']) * 1000 for r in conversion], 3),
        'clips_needing_padding': sum(1 for r in conversion if r['output_padded_frames'] > 0),
        'peak_gain_applied': sum(1 for r in conversion if r['peak_gain'] < 1),
        'output_rms_dbfs': describe([r['rms_dbfs'] for r in conversion]),
        'decode_ok': sum(1 for r in conversion if r['decode_ok']),
        'output_sample_rate': dict(Counter(r['sample_rate'] for r in conversion)),
    }

    # ---------- 伴奏对齐验证（最小二乘） ----------
    residual = [b['fit']['residual_db'] for b in backing]
    s['backing'] = {
        'clips': len(backing),
        'residual_db': describe(residual, 1),
        'below_minus_40': sum(1 for x in residual if x < -40),
        'below_minus_80': sum(1 for x in residual if x < -80),
        'vocal_minus_backing_lu': describe([b['vocal_lufs'] - b['backing_lufs'] for b in backing], 2),
        'processing_seconds': describe([b['processing_seconds'] for b in backing]),
    }

    # ---------- 响度归一化（入库） ----------
    s['loudness'] = {
        'songs': len(library),
        'target_lufs': library[0]['target_lufs'],
        'source_lufs': describe([r['loudness_source_lufs'] for r in library]),
        'normalized_lufs': describe([r['loudness_lufs'] for r in library]),
        'abs_error_lu': describe([abs(r['loudness_lufs'] - r['target_lufs']) for r in library]),
        'true_peak_dbtp': describe([r['true_peak_dbtp'] for r in library]),
        'with_backing': sum(1 for r in library if r.get('backing')),
    }

    # ---------- 人工审核（主观评测） ----------
    converted = {str(r['id']): r for r in conversion}
    per_batch = []
    for key, desc, lo, hi, date in BATCHES:
        ids = [i for i, r in converted.items() if lo <= r['number'] <= hi]
        passed = sum(1 for i in ids if verdicts.get(i, {}).get('verdict') == 'installed')
        rejected = sum(1 for i in ids if verdicts.get(i, {}).get('verdict') == 'rejected')
        per_batch.append({'batch': key, 'desc': desc, 'numbers': f'{lo}-{hi}', 'collected': date,
                          'reviewed': passed + rejected, 'passed': passed, 'rejected': rejected,
                          'pass_rate': round(passed / (passed + rejected), 3) if passed + rejected else None,
                          'wilson95': wilson(passed, passed + rejected)})
    total_pass = sum(b['passed'] for b in per_batch)
    total_rev = sum(b['reviewed'] for b in per_batch)
    # 11-20 复审：先装进歌库、后又下架（审核记录里的 rejected 时间晚于首轮）
    s['review'] = {
        'per_batch': per_batch, 'reviewed': total_rev, 'passed': total_pass,
        'pass_rate': round(total_pass / total_rev, 3),
        'rejected_in_rereview_2026_11_20': sum(1 for v in verdicts.values()
                                               if v['verdict'] == 'rejected' and v['at'].startswith('2026-11-20')),
        'library_songs': len(library),
        'wilson95_overall': wilson(total_pass, total_rev),
    }
    by = {b['batch']: b for b in per_batch}
    stat, df, p = chi2_independence([(b['passed'], b['rejected']) for b in per_batch])
    s['review']['tests'] = {
        'chi2_rounds_vs_verdict': {'chi2': stat, 'df': df, 'p': round(p, 4)},
        'fisher_R2_vs_R5_p': round(fisher_two_sided(by['R2']['passed'], by['R2']['rejected'],
                                                    by['R5']['passed'], by['R5']['rejected']), 4),
        'fisher_R2_vs_R3_p': round(fisher_two_sided(by['R2']['passed'], by['R2']['rejected'],
                                                    by['R3']['passed'], by['R3']['rejected']), 4),
        'fisher_R2_vs_R3R5_p': round(fisher_two_sided(by['R2']['passed'], by['R2']['rejected'],
                                                      by['R3']['passed'] + by['R5']['passed'],
                                                      by['R3']['rejected'] + by['R5']['rejected']), 5),
    }
    # 歌曲长度 / 原唱人声响度 与通过与否（探索性）
    groups = {'passed': [], 'rejected': []}
    for i, r in converted.items():
        v = verdicts.get(i, {}).get('verdict')
        if v in ('installed', 'rejected'):
            groups['passed' if v == 'installed' else 'rejected'].append(r)
    s['review']['by_verdict'] = {
        k: {'n': len(rows), 'source_seconds_median': round(st.median(r['source_seconds'] for r in rows), 2),
            'output_rms_dbfs_median': round(st.median(r['rms_dbfs'] for r in rows), 2)}
        for k, rows in groups.items()}

    s['model'] = model
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(s, ensure_ascii=False, indent=2) + '\n')

    # ---------- Markdown tables ----------
    (OUT / 'review_by_batch.md').write_text(md_table(
        ['轮次', '数据策略', '样本数', '通过', '未通过', '通过率', '95% Wilson 区间'],
        [[b['batch'], b['desc'], b['reviewed'], b['passed'], b['rejected'], f"{b['pass_rate']:.1%}",
          f"[{b['wilson95'][0]:.1%}, {b['wilson95'][1]:.1%}]"] for b in per_batch]
        + [['合计', '', total_rev, total_pass, total_rev - total_pass, f"{total_pass / total_rev:.1%}",
            f"[{s['review']['wilson95_overall'][0]:.1%}, {s['review']['wilson95_overall'][1]:.1%}]"]]))
    c, se, b, l = s['conversion'], s['separation'], s['backing'], s['loudness']
    (OUT / 'pipeline_metrics.md').write_text(md_table(
        ['环节', '指标', '结果'],
        [['人声分离', '片段数 / 格式与解码检查通过', f"{se['clips']} / {se['format_ok']}"],
         ['人声分离', '单段处理耗时 中位数（CPU）', f"{se['processing_seconds']['median']} s"],
         ['人声分离', '尾部静音被裁剪的片段', f"{se['tail_trimmed_clips']} 段，中位 {se['tail_trimmed_seconds']['median']} s"],
         ['人声分离', '起点移到句间停顿的片段', f"{se['start_shifted_clips']} 段"],
         ['RVC 换声', '片段数 / 解码通过', f"{c['clips']} / {c['decode_ok']}"],
         ['RVC 换声', '实时因子 RTF 中位数（MPS）', f"{c['rtf']['median']}（P75 {c['rtf']['p75']}，最大 {c['rtf']['max']}）"],
         ['RVC 换声', '总体加速比（音频时长 / 计算时长）', f"{c['speedup_x']}×"],
         ['RVC 换声', '输出与输入时长差', f"最大 {c['output_minus_input_ms']['max']} ms"],
         ['伴奏对齐', '最小二乘残差（相对原曲）', f"中位 {b['residual_db']['median']} dB，最差 {b['residual_db']['max']} dB"],
         ['伴奏对齐', '残差 < -40 dB（判定对齐）', f"{b['below_minus_40']}/{b['clips']}"],
         ['响度归一', '入库前响度 → 入库后', f"{l['source_lufs']['min']}~{l['source_lufs']['max']} LUFS → {l['normalized_lufs']['min']}~{l['normalized_lufs']['max']} LUFS"],
         ['响度归一', '与目标 -18 LUFS 的绝对误差', f"中位 {l['abs_error_lu']['median']} LU，最大 {l['abs_error_lu']['max']} LU"],
         ['响度归一', '真峰值', f"最大 {l['true_peak_dbtp']['max']} dBTP"]]))
    print(json.dumps({k: v for k, v in s.items() if k != 'model'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
