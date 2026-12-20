#!/usr/bin/env python3
"""Verify all vocals with the actual Applio loader and package the RVC inputs."""
import hashlib
import importlib.util
import json
import math
import os
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

from common import CACHE, ENGINE, SONGS as ROOT
os.environ.setdefault('MPLCONFIGDIR', str(CACHE / 'matplotlib'))
os.environ.setdefault('NUMBA_CACHE_DIR', str(CACHE / 'numba'))

import numpy as np
import soundfile as sf


def stamp(seconds):
    return f'{int(seconds)//60:02d}:{seconds%60:06.3f}'


def main():
    collection = json.loads((ROOT / 'metadata/collection.json').read_text())
    vocals = json.loads((ROOT / 'metadata/vocals.json').read_text())
    assert len(vocals) == 50, f'Expected 50 vocals, found {len(vocals)}'
    assert {row['id'] for row in vocals} == {row['id'] for row in collection}
    assert len({row['path'] for row in vocals}) == 50
    assert len(list((ROOT / 'vocals').glob('*.wav'))) == 50
    assert {row['number'] for row in vocals} == set(range(1, 51))
    original_by_id = {row['id']: row for row in collection}
    utils_path = ENGINE / 'rvc/lib/utils.py'
    spec = importlib.util.spec_from_file_location('local_applio_audio_loader', utils_path)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    checks, inputs = [], []
    for row in vocals:
        path = ROOT / row['path']
        data, rate = sf.read(str(path), dtype='float32')
        info = sf.info(str(path))
        expected = original_by_id[row['id']]['chorus']['duration']
        assert info.channels == 1 and rate == 44100 and info.subtype == 'PCM_16'
        assert abs(len(data)/rate-expected) < 2/rate
        assert np.isfinite(data).all() and np.max(np.abs(data)) < 0.999
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['format']['sha256']
        # Exercise the same loader used by RVC, including its resampling to feature/F0 input rate.
        converted = utils.load_audio_infer(str(path), 16000)
        assert converted.ndim == 1 and np.isfinite(converted).all()
        assert abs(len(converted)/16000-expected) < 0.002
        assert np.sqrt(np.mean(converted**2)) > 0.0005
        checks.append({'id': row['id'], 'number': row['number'],
                       'pcm_wav_ok': True, 'sha256_ok': True,
                       'rvc_load_16k_ok': True, 'rvc_input_samples': len(converted)})
        inputs.append({'number': row['number'], 'song_id': row['id'],
                       'title': row['title'], 'artist': row['artist'],
                       'input_audio': row['path'], 'duration_seconds': row['format']['duration'],
                       'source_start': row['source_start'], 'source_end': row['source_end']})
    seconds = sum(row['format']['duration'] for row in vocals)
    total_bytes = sum(row['format']['bytes'] for row in vocals)
    runtime = sum(row['processing_seconds'] for row in vocals)
    report = {'completed_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'count': 50, 'total_duration_seconds': seconds, 'total_bytes': total_bytes,
              'format': 'WAV PCM signed 16-bit, mono, 44100 Hz',
              'model': vocals[0]['model'], 'separation_device': sorted({row['device'] for row in vocals}),
              'processing_seconds': runtime,
              'format_checks': 50, 'rvc_loader_checks': 50, 'hash_checks': 50,
              'human_listened': False, 'checks': checks}
    (ROOT / 'metadata/vocal-validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (ROOT / 'metadata/rvc-inputs.json').write_text(json.dumps(inputs, ensure_ascii=False, indent=2))
    playlist = ['#EXTM3U']
    table = ['| 序号 | 人声文件 | 歌手 | 时长 | 原曲位置 |', '|---:|---|---|---:|---|']
    for row in vocals:
        playlist.extend([f"#EXTINF:{row['format']['duration']:.3f},{row['title']} - {row['artist']}", row['path']])
        table.append(f"| {row['number']:02d} | [{row['title']}]({quote(row['path'])}) | {row['artist']} | "
                     f"{row['format']['duration']:.2f} 秒 | {stamp(row['source_start'])}–{stamp(row['source_end'])} |")
    guide = f'''# RVC 人声输入：50 条热门歌曲副歌

处理日期：2026-11-16（Asia/Shanghai）。50 条，合计 {seconds/60:.1f} 分钟，WAV 总大小约 {total_bytes/1024/1024:.1f} MiB。

## 直接使用

将 `vocals/` 文件夹作为 Applio / RVC 的批量推理输入，选择已训练的目标音色模型及相应索引，即可转换。输出文件为转换后的人声。

- 格式：单声道、44,100 Hz、16 位 PCM WAV，文件名与原副歌编号一致。
- 本项目的 Applio `batch-infer` 使用 `--input-folder` 指向 `vocals/`，`--output-folder` 指向你选择的转换输出目录。
- `metadata/rvc-inputs.json` 是便于脚本遍历的素材清单；它本身不是 Applio 命令行参数。
- RVC 读取时会按内部处理要求重采样；无需提前将这些 WAV 转为 MP3 或再做音源分离。

这些人声提供歌曲旋律、节奏和发音，供已训练的 RVC 音色模型推理使用。

## 处理方法与检查

使用 `audio-separator` 和 `UVR-MDX-NET-Voc_FT.onnx`，通过 CoreML 加速。输入取自保留的完整源歌曲，在副歌两端各增加约 2 秒上下文，分离后再精确裁回原来的副歌范围。最终导出人声 WAV。

50 条均已通过 PCM 格式、声道数、采样率、时长、非静音、峰值、哈希与完整解码检查；另用项目现有 Applio 的 `load_audio_infer(..., 16000)` 对所有文件实际读取和重采样，50/50 通过。

复核时确认原第 43 条《感官过载》被平台标为纯音乐，已替换为同日飙升榜第 7 名、张杰演唱的《云还在唱歌》；原副歌清单和人声清单均已更新。

模型分离不能保证绝对无残留：部分录音可能保留少量和声、混响或乐器痕迹。未逐条人工听审；这份验证证明文件完整且可供 RVC 读取，不代表所有歌曲的分离听感相同。

## 人声清单

''' + '\n'.join(table) + '''

## 本地复用

在项目根目录执行：

```bash
bash run.sh separate --device cpu --threads 4
bash run.sh package-vocals
```

分离脚本会跳过已完成项，`--force` 可重新处理；若 CoreML 在其他机器不可用，使用 `--device cpu`。
'''
    (ROOT / '人声使用说明.md').write_text(guide)
    (ROOT / '人声播放列表.m3u8').write_text('\n'.join(playlist)+'\n')
    (ROOT / 'packages').mkdir(exist_ok=True)
    archive = ROOT / 'packages/RVC人声50首.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as package:
        package.write(ROOT / '人声使用说明.md', '人声使用说明.md')
        package.write(ROOT / '人声播放列表.m3u8', '人声播放列表.m3u8')
        package.write(ROOT / 'metadata/rvc-inputs.json', 'metadata/rvc-inputs.json')
        for row in vocals:
            package.write(ROOT / row['path'], row['path'])
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None
        assert sum(name.endswith('.wav') for name in package.namelist()) == 50
    print(json.dumps({key: value for key, value in report.items() if key != 'checks'}, ensure_ascii=False, indent=2))
    print('ZIP', archive, archive.stat().st_size)


if __name__ == '__main__':
    main()
