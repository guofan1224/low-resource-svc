"""一段本地音乐 → 人声 + 伴奏两轨（同一个分离模型 UVR-MDX-NET-Voc_FT，一遍出两轨），再按原曲求两轨的真实音量比例。
给「大肥鱼边唱边跳」用（12-08，video-remake/tools/mmd-sing.mjs 调用）：前后各留 context 秒上下文一起分，再切掉，和歌库的做法一样。

用法: bash run.sh stems --input 片段.wav --out 目录 [--context 2]
输出: 目录/人声.wav（单声道 16bit，换声用）、目录/伴奏.wav（立体声）、目录/stems.json（a、b：原曲 ≈ a·人声 + b·伴奏）
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from separate_vocals import FFMPEG, WORK, emit, load_separator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True, help='带前后上下文的片段（wav/m4a/mp3 都行）')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--context', type=float, default=2.0, help='片段前后各多出来的秒数（分完切掉）')
    parser.add_argument('--device', choices=['coreml', 'cpu'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    prepared = WORK / 'stems-input.wav'
    subprocess.run([FFMPEG, '-v', 'error', '-y', '-i', str(args.input), '-vn', '-ac', '2', '-ar', '44100', '-c:a', 'pcm_f32le', str(prepared)], check=True)
    separator = load_separator(args.device, args.threads, stem=None)
    files = separator.separate(str(prepared), custom_output_names={'Vocals': 'stems-vocals', 'Instrumental': 'stems-backing'})
    paths = {('Vocals' if 'vocals' in Path(f).name else 'Instrumental'): (Path(f) if Path(f).is_absolute() else WORK / f) for f in files}
    mix, rate = sf.read(str(prepared), dtype='float32', always_2d=True)
    total = len(mix) / rate
    c = args.context
    length = total - 2 * c
    vocal, backing = out / '人声.wav', out / '伴奏.wav'
    subprocess.run([FFMPEG, '-v', 'error', '-y', '-ss', f'{c:.6f}', '-i', str(paths['Vocals']), '-t', f'{length:.6f}',
                    '-ac', '1', '-ar', '44100', '-c:a', 'pcm_s16le', str(vocal)], check=True)
    subprocess.run([FFMPEG, '-v', 'error', '-y', '-ss', f'{c:.6f}', '-i', str(paths['Instrumental']), '-t', f'{length:.6f}',
                    '-ac', '2', '-ar', '44100', '-c:a', 'pcm_s16le', str(backing)], check=True)
    # 原曲 ≈ a·人声 + b·伴奏（两轨各自被峰值归一过，a、b 就是它们在原曲里的真实音量）；残差很小说明对齐了
    voc, _ = sf.read(str(vocal), dtype='float32', always_2d=True)
    bk, _ = sf.read(str(backing), dtype='float32', always_2d=True)
    s = round(c * rate)
    n = min(len(voc), len(bk), len(mix) - s)
    edge = min(int(1.5 * rate), n // 4)
    w = slice(edge, n - edge)
    target = mix[s:s + n].mean(axis=1)[w]
    basis = np.stack([voc[:n].mean(axis=1)[w], bk[:n].mean(axis=1)[w]], axis=1)
    (a, b), *_ = np.linalg.lstsq(basis, target, rcond=None)
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
    info = {'vocal_gain': round(float(a), 4), 'backing_gain': round(float(b), 4),
            'residual_db': round(float(db(target - basis @ np.array([a, b])) - db(target)), 1),
            'duration': round(n / rate, 3), 'vocal_rms_db': round(float(db(voc[:n].mean(axis=1))), 1)}
    (out / 'stems.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    for p in list(paths.values()) + [prepared]:
        p.unlink(missing_ok=True)
    emit('complete', **info)


if __name__ == '__main__':
    main()
