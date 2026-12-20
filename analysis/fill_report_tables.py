#!/usr/bin/env python3
"""把 results/objective/ 的实测结果生成报告表 4（消融）与表 7（验收预测），替换 docs/技术报告.md 中的占位符。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBJ = ROOT / 'results/objective'
REPORT = ROOT / 'docs/技术报告.md'


def ms(d, k, digits=3):
    return f"{d[k]['mean']:.{digits}f} ± {d[k]['std']:.{digits}f}"


def ablation_table():
    s = json.loads((OBJ / 'ablation_summary.json').read_text())
    rows = [('原唱人声（未转换）', f"{s['source_SIM_tgt']['mean']:.3f} ± {s['source_SIM_tgt']['std']:.3f}", '1', '—', '—')]
    names = [('alpha=0.0', 'α = 0（无检索）'), ('alpha=0.5', '**α = 0.5（本文）**'), ('alpha=1.0', 'α = 1.0（全检索）'),
             ('no-separation (alpha=0.5)', '不分离，直接转换混音（α = 0.5）')]
    for key, label in names:
        d = s[key]
        rows.append((label, ms(d, 'SIM_tgt'), ms(d, 'SIM_src'), ms(d, 'F0_RMSE_cents', 1), ms(d, 'VUV_error', 3)))
    head = '| 设置 | SIM<sub>tgt</sub> ↑ | SIM<sub>src</sub> ↓ | F0-RMSE（音分）↓ | 清浊判决误差 ↓ |\n|---|---|---|---|---|\n'
    return head + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows)


LABELS = {'SIM_tgt': '输出与目标的相似度 SIM<sub>tgt</sub>', 'SIM_src': '输出与原唱的相似度 SIM<sub>src</sub>',
          'src_SIM_tgt': '原唱与目标的相似度（转换前）', 'f0_median_hz': '原唱基频中位数 / Hz',
          'f0_p95_hz': '原唱基频 P95 / Hz', 'voiced_ratio': '有声帧占比',
          'unvoiced_energy_ratio': '无声帧能量占比（残留代理）', 'lowfreq_ratio_mix': '混音低频（< 150 Hz）能量占比',
          'seconds': '片段时长 / s', 'pitch_offset_semitones': '与目标音域的偏离 / 半音'}


def predict_table():
    s = json.loads((OBJ / 'predict_summary.json').read_text())
    rows = []
    for k, label in LABELS.items():
        d = s['single_feature'][k]
        a = d['AUC_accept_higher']
        auc, arrow = (a, '↑') if a >= 0.5 else (1 - a, '↓')
        rows.append((label, f"{d['median_accepted']:.3g}", f"{d['median_rejected']:.3g}", f"{auc:.3f}（{arrow}）"))
    lr = s['logistic_regression_5fold_x20']
    for k, label in (('all_features', '逻辑回归：全部特征'), ('objective_without_SIM', '逻辑回归：去掉 SIM'),
                     ('SIM_only', '逻辑回归：仅 SIM')):
        rows.append((label, '—', '—', f"{lr[k]['AUC_mean']:.3f} ± {lr[k]['AUC_std']:.3f}"))
    head = (f"| 特征 / 模型 | 通过组中位数（n = {s['accepted']}） | 未通过组中位数（n = {s['rejected']}） | AUC |\n"
            "|---|---|---|---|\n")
    return head + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows)


if __name__ == '__main__':
    text = REPORT.read_text()
    text = text.replace('@@ABLATION@@', ablation_table()).replace('@@PREDICT@@', predict_table())
    REPORT.write_text(text)
    print(ablation_table()); print(); print(predict_table())
