#!/usr/bin/env python3
"""测量目标说话人参考语音（target_reference.json 中的 40 条）的 RMVPE 基频分布 → results/objective/target_f0.json。"""
import json, sys, os, subprocess
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
LAB = Path(os.environ.get('WORKSPACE', ROOT))
sys.path.insert(0, str(LAB / 'engine'))
import torch
from rvc.lib.predictors.RMVPE import RMVPE0Predictor
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
rm = RMVPE0Predictor(str(LAB / 'engine/rvc/models/predictors/rmvpe.pt'), device=dev)
ref = json.loads((ROOT / 'results/objective/target_reference.json').read_text())
REFERENCE = Path(os.environ.get('REFERENCE_DIR', LAB / 'AI翻唱/reference'))
files = {p.name: p for d in sorted(REFERENCE.glob('2026-12-0*')) for p in (d / 'audio').glob('*.mp3')}
f0s = []
for name in ref['files']:
    a = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', str(files[name]), '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'],
                                     capture_output=True, check=True).stdout, dtype='<f4').copy()
    f = rm.infer_from_audio(a, thred=0.03)
    f0s.append(f[f > 0])
allf = np.concatenate(f0s)
out = {'n_utterances': len(f0s), 'voiced_frames': int(len(allf)), 'f0_median_hz': float(np.median(allf)),
       'f0_p5_hz': float(np.percentile(allf, 5)), 'f0_p95_hz': float(np.percentile(allf, 95))}
(ROOT / 'results/objective/target_f0.json').write_text(json.dumps(out, indent=1))
print(out)
