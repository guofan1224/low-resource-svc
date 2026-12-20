#!/usr/bin/env python3
"""README 示例图：同一段副歌的原曲混音、分离人声、转换结果、不分离直接转换的梅尔频谱，以及原唱与转换结果的基频轨迹。

需要本地工作区中的音频（WORKSPACE，默认仓库根目录）与 run_objective_eval.py prepare 生成的转换结果（.cache/objective/）：
  engine/.venv/bin/python analysis/make_example_figure.py [段号，默认 157] [起始秒] [时长秒]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAB = Path(os.environ.get('WORKSPACE', ROOT))
WORK = ROOT / '.cache/objective'
OBJ = ROOT / 'results/objective'
FIG = ROOT / 'results/figures'
SR = 16000
BLUE, ORANGE, TEXT, TEXT2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'font.family': ['Hiragino Sans GB', 'Heiti SC', 'Arial Unicode MS', 'sans-serif'], 'font.size': 8,
    'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': TEXT2, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
    'axes.titlesize': 8.5, 'axes.titlecolor': TEXT, 'savefig.dpi': 220, 'axes.unicode_minus': False,
    'mathtext.fontset': 'stix',
})


def decode(path, start, dur):
    cmd = ['ffmpeg', '-v', 'error', '-ss', f'{start:.3f}', '-t', f'{dur:.3f}', '-i', str(path),
           '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-']
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype='<f4').copy()


def mel_db(audio):
    import librosa
    m = librosa.feature.melspectrogram(y=audio, sr=SR, n_fft=1024, hop_length=160, n_mels=96, fmin=40, fmax=8000)
    return librosa.power_to_db(m, ref=np.max, top_db=75)


def main():
    number = int(sys.argv[1]) if len(sys.argv) > 1 else 157
    start = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    dur = float(sys.argv[3]) if len(sys.argv) > 3 else 12.0
    clip = next(c for c in json.loads((OBJ / 'ablation_per_clip.json').read_text()) if c['number'] == number)
    title = next(c['title'] for c in json.loads((ROOT / 'results/records/collection.json').read_text())
                 if c['chorus']['number'] == number)
    sources = [('(a) 原曲混音（输入）', WORK / f'{number:03d}-mix.wav'),
               ('(b) 分离人声 $v$（MDX-Net，±2 s 上下文）', LAB / clip['vocal']),
               ('(c) 转换结果 $\\hat{y}$（检索率 $\\alpha=0.5$）', WORK / f'{number:03d}-vocal-a0.5.wav'),
               ('(d) 对照：不分离，直接转换混音', WORK / f'{number:03d}-mix-a0.5.wav')]
    audio = [decode(p, start, dur) for _, p in sources]
    sys.path.insert(0, str(LAB / 'engine'))
    import torch
    from rvc.lib.predictors.RMVPE import RMVPE0Predictor
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    rmvpe = RMVPE0Predictor(str(LAB / 'engine/rvc/models/predictors/rmvpe.pt'), device=device)
    f_src, f_out = rmvpe.infer_from_audio(audio[1], thred=0.03), rmvpe.infer_from_audio(audio[2], thred=0.03)

    fig, axes = plt.subplots(5, 1, figsize=(7.2, 7.4), sharex=True,
                             gridspec_kw={'height_ratios': [1, 1, 1, 1, 1.15], 'hspace': 0.42})
    extent = [0, dur, 0, 96]
    ticks = [0, 32, 64, 96]
    for ax, (name, _), a in zip(axes[:4], sources, audio):
        ax.imshow(mel_db(a), origin='lower', aspect='auto', cmap='Greys', extent=extent, vmin=-75, vmax=0,
                  interpolation='nearest')
        ax.set_title(name, loc='left')
        ax.set_yticks(ticks, ['', '', '', '8 kHz'])
        ax.set_ylabel('梅尔频带', fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
    ax = axes[4]
    t = np.arange(len(f_src)) / 100
    src = np.where(f_src > 0, f_src, np.nan)
    out = np.where(f_out[:len(f_src)] > 0, f_out[:len(f_src)], np.nan)
    ax.plot(t, src, color=ORANGE, lw=2.2, alpha=0.55, label='原唱分离人声')
    ax.plot(t[:len(out)], out, color=BLUE, lw=1.0, label='转换结果')
    ax.set_yscale('log')
    ax.set_yticks([150, 200, 300, 400, 600], ['150', '200', '300', '400', '600'])
    ax.minorticks_off()
    ax.set_ylabel('基频 / Hz', fontsize=7)
    ax.set_xlabel('时间 / s')
    ax.grid(True, axis='y', color=GRID, lw=0.6)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.set_title('(e) 基频轨迹（RMVPE）：旋律由原唱人声直接保留', loc='left')
    ax.legend(loc='upper right', frameon=False, fontsize=7, ncol=2)
    a, n = clip['alpha=0.5'], clip['no-separation (alpha=0.5)']
    fig.suptitle(f'示例：《{title}》副歌（第 {number} 段，已通过验收；截取前 {dur:.0f} s）', x=0.01, y=1.0, ha='left',
                 fontsize=10, weight='bold', color=TEXT)
    fig.text(0.01, 0.966, f"整段实测：目标说话人相似度 {clip['source']['SIM_tgt']:.3f} → {a['SIM_tgt']:.3f}；"
             f"基频误差 {a['F0_RMSE_cents']:.0f} 音分（不分离时 {n['F0_RMSE_cents']:.0f} 音分）",
             fontsize=7.8, color=TEXT2, ha='left')
    fig.subplots_adjust(top=0.925)
    fig.savefig(FIG / 'f5_example.png', bbox_inches='tight', pad_inches=0.05)
    print('->', FIG / 'f5_example.png')


if __name__ == '__main__':
    main()
