#!/usr/bin/env python3
"""技术报告用图（静态 PNG，打印用浅色主题）。数据全部来自 results/records/ 的真实运行记录。

  python3 analysis/summarize_results.py      # 先生成 results/tables/summary.json
  python analysis/make_figures.py            # 需要 matplotlib（任一装了 matplotlib 的环境即可）

图 1  系统流程（训练 + 推理）
图 2  五个批次的人工审核结果
图 3  RVC 换声耗时与片段时长（Apple M 系列 MPS）
图 4  平台副歌标注被“整句歌词对齐”修正的幅度
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / 'results/records'
FIG = ROOT / 'results/figures'

# Reference palette (dataviz skill, light mode): categorical slot 1/2 + neutral text inks
BLUE, ORANGE = '#257de0', '#f47230'
TEXT, TEXT2, GRID, SURFACE = '#191919', '#666666', '#e6e6e6', '#ffffff'
plt.rcParams.update({
    'font.family': ['Hiragino Sans GB', 'Heiti SC', 'Arial Unicode MS', 'sans-serif'],
    'font.size': 9, 'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': TEXT2, 'xtick.color': TEXT2,
    'ytick.color': TEXT2, 'axes.titlesize': 10, 'axes.titlecolor': TEXT, 'axes.titleweight': 'bold',
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURFACE,
    'axes.facecolor': SURFACE, 'savefig.dpi': 300, 'axes.unicode_minus': False,
})


def load(name):
    return json.loads((REC / name).read_text())


def caveat(fig, text):
    fig.text(0.01, 0.01, text, fontsize=7, color=TEXT2, ha='left', va='bottom')


# ---------------------------------------------------------------- 图 1：流程
def fig_pipeline():
    """Research-style architecture figure: (a) offline training, (b) cascaded inference with verification + feedback."""
    from matplotlib.patches import Ellipse, Rectangle
    TRAIN, FROZEN, OURS, OP = '#dbe8f8', '#ececec', '#fde3d3', '#ffffff'
    EDGE, LINE, TEDGE, FB = '#4a4a4a', '#555555', '#2f6fbf', '#c0541c'
    with plt.rc_context({'mathtext.fontset': 'stix'}):
        fig, ax = plt.subplots(figsize=(7.2, 3.85))
        ax.set_xlim(0, 100), ax.set_ylim(0, 53), ax.axis('off')

        def box(x0, y0, x1, y1, title, sub=None, fc=OP, ec=EDGE, lw=0.8, fs=6.5, sfs=5.5, z=2):
            ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.8',
                                        fc=fc, ec=ec, lw=lw, zorder=z))
            cx = (x0 + x1) / 2
            if sub:
                n = sub.count('\n') + 1
                ty = (y0 + y1) / 2 + 0.95 * n
                ax.text(cx, ty, title, ha='center', va='center', fontsize=fs, color=TEXT, zorder=z + 1)
                ax.text(cx, ty - 1.25 - 0.95 * n, sub, ha='center', va='center', fontsize=sfs, color='#3a3a3a',
                        zorder=z + 1, linespacing=1.15)
            else:
                ax.text(cx, (y0 + y1) / 2, title, ha='center', va='center', fontsize=fs, color=TEXT, zorder=z + 1)

        def arrow(p0, p1, ls='-', color=LINE):
            ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=6, color=color, lw=0.75,
                                         ls=ls, shrinkA=0, shrinkB=0, zorder=4))

        def line(xs, ys, ls='-', color=LINE):
            ax.plot(xs, ys, color=color, lw=0.75, ls=ls, zorder=3, solid_capstyle='butt')

        def label(x, y, t, fs=6.0, color='#222222', ha='center'):
            ax.text(x, y, t, ha=ha, va='center', fontsize=fs, color=color, zorder=5)

        def panel(y0, y1, text):
            ax.add_patch(FancyBboxPatch((0.4, y0), 99.2, y1 - y0, boxstyle='round,pad=0,rounding_size=1.2',
                                        fc='none', ec='#9a9a9a', lw=0.7, ls=(0, (3, 2)), zorder=1))
            ax.text(1.6, y1 - 1.5, text, ha='left', va='center', fontsize=7.0, color=TEXT, weight='bold')

        # ---------------- (a) offline training ----------------
        panel(32.4, 52.6, '(a) 离线训练（Applio / A100）')
        box(1.8, 35.0, 12.8, 46.5, '目标说话人', 'Breeze-TTS-2\n合成语音\n45 min，无歌唱')
        box(15.2, 36.5, 25.2, 45.0, '预处理', '切片 · 高通\n重采样 40 kHz')
        box(28.0, 41.6, 39.0, 47.6, 'RMVPE', '基频 $F_0$', fc=FROZEN)
        box(28.0, 33.6, 39.0, 39.6, 'ContentVec', '$c\\in\\mathbb{R}^{768}$', fc=FROZEN)
        arrow((12.8, 40.8), (15.2, 40.8))
        line([25.2, 26.5], [40.8, 40.8]); line([26.5, 26.5], [36.6, 44.6])
        arrow((26.5, 44.6), (28.0, 44.6)); arrow((26.5, 36.6), (28.0, 36.6))
        ax.add_patch(FancyBboxPatch((44.0, 33.6), 37.0, 15.4, boxstyle='round,pad=0,rounding_size=1.0',
                                    fc=TRAIN, ec=TEDGE, lw=0.9, zorder=1.5))
        label(62.5, 47.6, '生成器 $G_\\theta$（27.5 M 参数）', fs=6.6, color=TEXT)
        box(45.5, 40.4, 58.5, 46.0, '先验编码器', 'Transformer × 6', fs=6.2, sfs=5.2)
        box(62.0, 40.4, 79.5, 46.0, 'NSF-HiFiGAN 声码器', '正弦激励 → 40 kHz', fs=6.2, sfs=5.2)
        box(45.5, 34.4, 58.5, 39.2, '后验编码器', fs=6.2)
        box(62.0, 34.4, 79.5, 39.2, '归一化流 × 4', fs=6.2)
        arrow((58.5, 36.8), (62.0, 36.8)); label(60.25, 37.9, '$z$')
        arrow((70.75, 39.2), (70.75, 40.4))
        arrow((39.0, 44.6), (45.5, 44.6)); label(42.2, 45.6, '$F_0$')
        line([39.0, 41.4], [36.6, 36.6]); line([41.4, 41.4], [36.6, 42.2]); arrow((41.4, 42.2), (45.5, 42.2))
        label(42.6, 39.4, '$c$')
        box(84.5, 38.0, 98.2, 46.5, '判别器 $D$', 'MPD × 8 + MSD', fc=TRAIN, ec=TEDGE)
        arrow((81.0, 43.5), (84.5, 43.5)); label(82.75, 44.6, '$\\hat y$')
        label(91.35, 35.3, '$\\mathcal{L}_{adv}+2\\mathcal{L}_{fm}$\n$+\\,45\\mathcal{L}_{mel}+\\mathcal{L}_{KL}$', fs=5.6)
        # legend
        for i, (fc, ec, lab) in enumerate(((TRAIN, TEDGE, '可训练'), (FROZEN, EDGE, '冻结预训练'),
                                           (OURS, EDGE, '本文提出'), (OP, EDGE, '数据 / 非参数运算'))):
            x = 44.5 + i * 12.6
            ax.add_patch(FancyBboxPatch((x, 50.35), 2.2, 1.4, boxstyle='round,pad=0,rounding_size=0.3',
                                        fc=fc, ec=ec, lw=0.7, zorder=2))
            label(x + 2.8, 51.05, lab, fs=5.8, color=TEXT, ha='left')

        # ---------------- (b) cascaded inference ----------------
        panel(0.4, 31.6, '(b) 级联推理（Apple M2）')
        box(1.8, 14.5, 9.8, 23.5, '输入筛选', '$x,\\ \\mathcal{L},\\ A$', fc=OURS, sfs=6.0)
        box(12.2, 14.5, 22.7, 23.5, '$\\mathcal{T}$  结构化定位', '算法 1\n歌词句边界对齐', fc=OURS)
        box(25.1, 14.5, 35.6, 23.5, '$\\mathcal{S}$  上下文分离', 'MDX-Net\n± 2 s 上下文', fc=OURS)
        box(38.0, 14.5, 48.5, 23.5, '$\\mathcal{R}$  边界修整', '算法 2\n能量驱动', fc=OURS)
        arrow((9.8, 19.0), (12.2, 19.0))
        arrow((22.7, 19.0), (25.1, 19.0)); label(23.9, 24.5, '$[t_s,t_e]$', fs=5.8)
        arrow((35.6, 19.0), (38.0, 19.0)); label(36.8, 24.5, '$\\hat s_v$')
        line([48.5, 50.2], [19.0, 19.0]); label(49.35, 24.5, '$v$')
        line([50.2, 50.2], [12.3, 23.2])
        arrow((50.2, 23.2), (51.6, 23.2)); arrow((50.2, 12.3), (51.6, 12.3))
        box(51.6, 20.6, 61.8, 25.8, 'ContentVec', fc=FROZEN, fs=6.0)
        box(51.6, 9.7, 61.8, 14.9, 'RMVPE', fc=FROZEN, fs=6.0)
        box(64.0, 19.6, 75.4, 26.6, '检索融合', '$\\tilde c_t=\\alpha\\sum w_{t,i}v_{t,i}$\n$+\\,(1-\\alpha)\\,c_t$', sfs=5.4)
        arrow((61.8, 23.2), (64.0, 23.2)); label(62.9, 24.3, '$c_t$')
        box(78.0, 9.7, 89.0, 25.8, '$G_\\theta$', '推理\n（参数冻结）', fc=TRAIN, ec=TEDGE, fs=7.2)
        arrow((75.4, 23.2), (78.0, 23.2)); label(76.7, 24.3, '$\\tilde c_t$')
        arrow((61.8, 12.3), (78.0, 12.3)); label(69.9, 13.6, '$F_0$ · 掩码 $m_t$（$\\beta=0.33$）', fs=5.4)
        arrow((89.0, 17.75), (92.2, 17.75)); ax.text(94.2, 17.75, '$\\hat y$', fontsize=8.5, ha='center', va='center')
        line([94.2, 94.2], [16.2, 9.2]); arrow((94.2, 9.2), (94.2, 8.4))
        # retrieval index: built from training features, queried at inference
        cx, y0, w, h = 33.5, 26.5, 8.4, 3.7
        ax.add_patch(Rectangle((cx - w / 2, y0), w, h, fc=FROZEN, ec='none', zorder=2))
        line([cx - w / 2] * 2, [y0, y0 + h], color=EDGE); line([cx + w / 2] * 2, [y0, y0 + h], color=EDGE)
        ax.add_patch(Ellipse((cx, y0), w, 1.6, fc=FROZEN, ec=EDGE, lw=0.75, zorder=1.9))
        ax.add_patch(Ellipse((cx, y0 + h), w, 1.6, fc='#f7f7f7', ec=EDGE, lw=0.75, zorder=3))
        label(cx, y0 + 2.05, 'Faiss 索引', fs=5.6, color=TEXT); label(cx, y0 + 0.55, 'IVF3512', fs=5.2, color=TEXT)
        arrow((33.5, 33.6), (33.5, y0 + h + 0.8))
        line([cx + w / 2, 69.7], [28.35, 28.35], ls=(0, (2, 1.5))); arrow((69.7, 28.35), (69.7, 26.6), ls='-')
        label(53.0, 29.45, '$k=8$ 近邻检索（训练集 137,002 帧）', fs=5.6)
        arrow((79.5, 33.6), (79.5, 25.8)); label(80.6, 29.6, '$\\theta$', fs=6.6)
        # consistency verification and final output
        box(49.5, 1.6, 98.2, 8.4, '一致性验证 $\\mathcal{C}$（时长 / 分离 / 响度；内容寻址可复现）',
            '$|T(\\hat y)-T(v)|\\leq\\varepsilon_t$  ·  $\\rho\\leq\\rho_{\\max}$  ·  $|\\mathrm{LUFS}(\\hat y)-L^*|\\leq\\varepsilon_L$',
            fc=OURS, fs=6.1, sfs=5.6)
        box(20.5, 1.6, 45.5, 8.4, '输出歌声 $\\hat y$', '与伴奏、歌词时间轴逐样本对齐', fc=OP, fs=6.4)
        arrow((49.5, 5.0), (45.5, 5.0))
        fig.savefig(FIG / 'f1_pipeline.png', bbox_inches='tight', pad_inches=0.03)
        plt.close(fig)


# ---------------------------------------------------------------- 图 2：审核
def fig_review(summary):
    rows = summary['review']['per_batch']
    labels = [f"{r['batch']}  {r['desc']}" for r in rows][::-1]
    passed = [r['passed'] for r in rows][::-1]
    rejected = [r['rejected'] for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    y = range(len(rows))
    ax.barh(y, passed, color=BLUE, height=0.56, label='通过', edgecolor=SURFACE, linewidth=1)
    ax.barh(y, rejected, left=passed, color=ORANGE, height=0.56, label='未通过', edgecolor=SURFACE, linewidth=1)
    for i, (p, r) in enumerate(zip(passed, rejected)):
        ax.text(p / 2, i, str(p), ha='center', va='center', color='white', fontsize=7.5, weight='bold')
        ax.text(p + r / 2, i, str(r), ha='center', va='center', color=TEXT, fontsize=7.5)
        ax.text(p + r + 1, i, f'{p / (p + r):.0%}', ha='left', va='center', color=TEXT, fontsize=8)
    ax.set_yticks(list(y), labels, fontsize=8)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 60)
    ax.set_xlabel('样本数（右侧百分比 = 验收通过率）')
    ax.xaxis.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
    ax.set_title('五轮数据迭代的人工主观验收结果（n = 189，模型与参数固定）', loc='left')
    ax.legend(loc='lower right', frameon=False, fontsize=7.5, ncol=1)
    caveat(fig, '验收维度：目标音色相似度、伴奏残留与失真、内容适用性；单一评审者。χ²(4) = 13.03，p = 0.011。')
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / 'f2_review_by_batch.png')
    plt.close(fig)


# ---------------------------------------------------------------- 图 3：速度
def fig_speed(summary):
    conv = load('conversion-results.json')
    x = [r['source_seconds'] for r in conv]
    y = [r['conversion_seconds'] for r in conv]
    med = summary['conversion']['rtf']['median']
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot([0, 72], [0, 72], color=TEXT2, lw=0.9, ls='--')
    ax.plot([0, 72], [0, 72 * med], color=BLUE, lw=0.9, alpha=0.8)
    ax.text(2, 96, f'虚线：实时线 RTF = 1\n蓝线：中位 RTF = {med:.2f}', color=TEXT, fontsize=7.5, va='top')
    ax.scatter(x, y, s=16, color=BLUE, alpha=0.75, edgecolors=SURFACE, linewidths=0.6, zorder=3)
    ax.set_xlim(0, 72), ax.set_ylim(0, 100)
    ax.set_xlabel('输入人声时长 / s'), ax.set_ylabel('推理耗时 / s')
    ax.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
    ax.set_title('转换耗时与片段时长（189 段，Apple Silicon MPS）', loc='left')
    slow = [r for r in conv if r['conversion_seconds'] > r['source_seconds']]
    late = sum(1 for r in slow if r['created_at'].startswith('2026-11-18'))
    caveat(fig, f'RTF > 1 共 {len(slow)} 段，其中 {late} 段在同机高负载、低优先级（nice 10）条件下测得。')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / 'f3_conversion_speed.png')
    plt.close(fig)


# ---------------------------------------------------------------- 图 4：副歌边界修正
def fig_snap():
    col = load('collection.json')
    snapped = [c['chorus'] for c in col if c['chorus']['method'].startswith('NetEase')]
    start = [(c['start'] + 0.25) - c['platform_start'] for c in snapped]   # + = later than annotation
    end = [(c['end'] + 0.1) - c['platform_end'] for c in snapped]
    bins = [i * 0.5 for i in range(-14, 23)]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
    for ax, data, name, color in ((axes[0], start, '起点', BLUE), (axes[1], end, '终点', BLUE)):
        ax.hist(data, bins=bins, color=color, edgecolor=SURFACE, linewidth=0.8)
        ax.axvline(0, color=TEXT2, lw=0.8, ls='--')
        moved = sum(1 for v in data if abs(v) > 0.8)
        ax.set_title(f'{name}：{moved}/{len(data)} 首移动 > 0.8 s', loc='left', fontsize=9)
        ax.set_xlabel(f'修正后{name} − 平台标注{name} / s')
        ax.yaxis.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
    axes[0].set_ylabel('歌曲数')
    fig.suptitle('平台副歌弱标注对齐至歌词句边界的修正量（176 首）', x=0.01, ha='left',
                 fontsize=10, weight='bold', color=TEXT)
    caveat(fig, '正值表示晚于平台标注。弱标注本质为试听窗口，终点常落在句中，修正后多向后延伸至下一句之前。')
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(FIG / 'f4_chorus_snap.png')
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    summary = json.loads((ROOT / 'results/tables/summary.json').read_text())
    fig_pipeline()
    fig_review(summary)
    fig_speed(summary)
    fig_snap()
    print('figures ->', FIG)


if __name__ == '__main__':
    main()
