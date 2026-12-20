#!/usr/bin/env python3
"""客观评测（真实运行）：E6a 检索率消融、E7a 不分离基线、E7d 用客观特征预测人工验收。

需要本地工作区中的音频（AI翻唱/）与模型权重（models/、engine/rvc/models/），以及 RVC 推理环境（torch、faiss、transformers、sklearn）：
  engine/.venv/bin/python analysis/run_objective_eval.py prepare   # 换声 + 基频 + 声学特征（不需要说话人模型）
  engine/.venv/bin/python analysis/run_objective_eval.py embed     # 说话人相似度 + 汇总（WAVLM_DIR 为 microsoft/wavlm-base-plus-sv 本地目录）

指标
  SIM_tgt  WavLM-Base-Plus-SV x-vector 与目标说话人参考集（同一 TTS 声线的 40 条说话语音，REFERENCE_DIR）均值嵌入的余弦相似度
  SIM_src  与原唱分离人声的余弦相似度（越低说明源音色泄漏越少）
  F0-RMSE  输出与原唱人声 RMVPE 基频之差（音分，只统计两者都有声的帧）
输出：results/objective/*.json
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = Path(os.environ.get('WORKSPACE', ROOT))
ENGINE = LAB / 'engine'
SONGS = LAB / 'AI翻唱/歌单'
REFERENCE = Path(os.environ.get('REFERENCE_DIR', LAB / 'AI翻唱/reference'))
OUT = ROOT / 'results/objective'
WORK = ROOT / '.cache/objective'
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import numpy as np
import soundfile as sf
import torch

SPEC = json.loads((LAB / 'models/active-model.json').read_text())
MODEL, INDEX = LAB / SPEC['model']['path'], LAB / SPEC['index']['path']
RESULTS = LAB / 'AI翻唱/成品' / SPEC['release']
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
SR = 16000
CROP = 20  # seconds used for speaker embeddings


def log(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def decode(path, start=None, end=None, sr=SR):
    cmd = ['ffmpeg', '-v', 'error']
    if start is not None:
        cmd += ['-ss', f'{start:.3f}', '-t', f'{end - start:.3f}']
    cmd += ['-i', str(path), '-ac', '1', '-ar', str(sr), '-f', 'f32le', '-']
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype='<f4').copy()


WAVLM = Path(os.environ.get('WAVLM_DIR', ROOT / '.cache/wavlm-base-plus-sv'))


class Models:
    def __init__(self, speaker=False):
        if speaker:
            from transformers import AutoFeatureExtractor, WavLMForXVector
            self.fe = AutoFeatureExtractor.from_pretrained(str(WAVLM))
            self.sv = WavLMForXVector.from_pretrained(str(WAVLM)).eval()
        sys.path.insert(0, str(ENGINE))
        from rvc.lib.predictors.RMVPE import RMVPE0Predictor
        self.rmvpe = RMVPE0Predictor(str(ENGINE / 'rvc/models/predictors/rmvpe.pt'), device=DEVICE)
        self.converter = None

    @torch.inference_mode()
    def embed(self, audio):
        audio = audio[:CROP * SR]
        inputs = self.fe(audio, sampling_rate=SR, return_tensors='pt')
        e = self.sv(**inputs).embeddings[0]
        return torch.nn.functional.normalize(e, dim=-1).numpy()

    def f0(self, audio):
        return self.rmvpe.infer_from_audio(audio, thred=0.03)

    def convert(self, src, dst, index_rate):
        if self.converter is None:
            cwd = os.getcwd()
            os.chdir(ENGINE)
            from rvc.infer.infer import VoiceConverter

            class Cached(VoiceConverter):
                def cleanup_model(self):
                    pass
            self.converter = Cached()
            if self.converter.config.device == 'mps':
                self.converter.config.x_center, self.converter.config.x_query, self.converter.config.x_max = 6, 2, 8
            os.chdir(cwd)
        cwd = os.getcwd()
        os.chdir(ENGINE)
        try:
            self.converter.convert_audio(
                audio_input_path=str(src), audio_output_path=str(dst), model_path=str(MODEL),
                index_path=str(INDEX), export_format='WAV', pitch=0, f0_method='rmvpe', index_rate=index_rate,
                volume_envelope=1.0, protect=0.33, embedder_model='contentvec', inference_engine='torch', sid=0)
            if DEVICE == 'mps':
                torch.mps.synchronize()
        finally:
            os.chdir(cwd)


def cos(a, b):
    return float(np.dot(a, b))


def f0_rmse(f_out, f_src):
    n = min(len(f_out), len(f_src))
    a, b = f_out[:n], f_src[:n]
    both = (a > 0) & (b > 0)
    cents = 1200 * np.log2(a[both] / b[both])
    return float(np.sqrt(np.mean(cents ** 2))), float(np.mean((a > 0) != (b > 0)))


def target_reference(models, n=40, seed=0):
    files = sorted(p for d in sorted(REFERENCE.glob('2026-12-0*')) for p in (d / 'audio').glob('*.mp3'))
    rng = random.Random(seed)
    rng.shuffle(files)
    embs, used = [], []
    for p in files:
        audio = decode(p)
        if 3 * SR <= len(audio) <= 12 * SR:
            embs.append(models.embed(audio))
            used.append(p.name)
        if len(embs) == n:
            break
    centroid = np.mean(embs, axis=0)
    centroid /= np.linalg.norm(centroid)
    within = [cos(e, centroid) for e in embs]
    return centroid, {'n': len(embs), 'files': used, 'within_reference_sim_mean': float(np.mean(within)),
                      'within_reference_sim_min': float(np.min(within))}


def load_rows():
    conversion = {r['id']: r for r in json.loads((RESULTS / 'results.json').read_text())}
    vocals = {r['id']: r for r in json.loads((SONGS / 'metadata/vocals.json').read_text())}
    verdicts = json.loads((LAB / 'AI翻唱/歌库/审核记录.json').read_text())
    rows = []
    for i, r in conversion.items():
        v = verdicts.get(str(i), {}).get('verdict')
        if v in ('installed', 'rejected'):
            rows.append({'id': i, 'number': r['number'], 'seconds': r['source_seconds'],
                         'accepted': v == 'installed', 'output': RESULTS / r['wav'],
                         'vocal': SONGS / vocals[i]['path'], 'original': SONGS / vocals[i]['source_original'],
                         'vocal_start': vocals[i]['vocal_start'], 'vocal_end': vocals[i]['vocal_end']})
    return sorted(rows, key=lambda r: r['number'])


SETTINGS = [('alpha=0.0', 0.0, 'vocal'), ('alpha=0.5', 0.5, 'vocal'), ('alpha=1.0', 1.0, 'vocal'),
            ('no-separation (alpha=0.5)', 0.5, 'mix')]


def out_path(number, inp, alpha):
    return WORK / f"{number:03d}-{inp}-a{alpha}.wav"


def subset_rows():
    rows = load_rows()
    rng = random.Random(0)
    short = [r for r in rows if r['seconds'] <= 35]
    return rng.sample([r for r in short if r['accepted']], 5) + rng.sample([r for r in short if not r['accepted']], 5)


def ablation_prepare(models):
    """Convert the 10-clip subset under 4 settings and measure melody preservation (F0) — no speaker model needed."""
    WORK.mkdir(parents=True, exist_ok=True)
    per = []
    for r in subset_rows():
        f_src = models.f0(decode(r['vocal']))
        mix_path = WORK / f"{r['number']:03d}-mix.wav"
        if not mix_path.exists():
            sf.write(mix_path, decode(r['original'], r['vocal_start'], r['vocal_end'], 44100), 44100, subtype='PCM_16')
        item = {'number': r['number'], 'accepted': r['accepted'], 'seconds': r['seconds'], 'vocal': str(r['vocal'].relative_to(LAB))}
        for name, alpha, inp in SETTINGS:
            dst = out_path(r['number'], inp, alpha)
            t0 = time.monotonic()
            if not dst.exists():
                models.convert(r['vocal'] if inp == 'vocal' else mix_path, dst, alpha)
            rmse, vuv = f0_rmse(models.f0(decode(dst)), f_src)
            item[name] = {'F0_RMSE_cents': rmse, 'VUV_error': vuv, 'convert_seconds': round(time.monotonic() - t0, 1)}
            log(stage='ablation', number=r['number'], setting=name, **item[name])
        per.append(item)
        (OUT / 'ablation_per_clip.json').write_text(json.dumps(per, ensure_ascii=False, indent=1))


def predict_prepare(models):
    """Acoustic features of all 189 reviewed clips (no speaker model needed)."""
    rows = load_rows()
    path = OUT / 'predict_features.json'
    feats = {r['number']: r for r in json.loads(path.read_text())} if path.exists() else {}
    for r in rows:
        if r['number'] in feats:
            continue
        src = decode(r['vocal'])
        mix = decode(r['original'], r['vocal_start'], r['vocal_end'])
        f = models.f0(src)
        voiced = f[f > 0]
        frame = SR // 100
        n = min(len(f), len(src) // frame)
        energy = np.array([np.sum(src[i * frame:(i + 1) * frame] ** 2) for i in range(n)])
        spec = np.abs(np.fft.rfft(mix)) ** 2
        freqs = np.fft.rfftfreq(len(mix), 1 / SR)
        band = (freqs >= 20) & (freqs < 8000)
        feats[r['number']] = {
            'number': r['number'], 'accepted': r['accepted'], 'seconds': r['seconds'],
            'output': str(r['output'].relative_to(LAB)), 'vocal': str(r['vocal'].relative_to(LAB)),
            'f0_median_hz': float(np.median(voiced)) if len(voiced) else 0.0,
            'f0_p95_hz': float(np.percentile(voiced, 95)) if len(voiced) else 0.0,
            'voiced_ratio': float(np.mean(f > 0)),
            'unvoiced_energy_ratio': float(energy[f[:n] == 0].sum() / max(energy.sum(), 1e-12)),
            'lowfreq_ratio_mix': float(spec[(freqs >= 20) & (freqs < 150)].sum() / spec[band].sum()),
        }
        log(stage='features', **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in feats[r['number']].items()
                                 if k not in ('output', 'vocal')})
        if len(feats) % 10 == 0:
            path.write_text(json.dumps(sorted(feats.values(), key=lambda x: x['number']), ensure_ascii=False, indent=1))
    path.write_text(json.dumps(sorted(feats.values(), key=lambda x: x['number']), ensure_ascii=False, indent=1))


def embed_all(models, centroid, ablation_only=False):
    per = json.loads((OUT / 'ablation_per_clip.json').read_text())
    for item in per:
        if 'source' in item:
            continue
        e_src = models.embed(decode(LAB / item['vocal']))
        item['source'] = {'SIM_tgt': cos(e_src, centroid)}
        for name, alpha, inp in SETTINGS:
            e = models.embed(decode(out_path(item['number'], inp, alpha)))
            item[name].update(SIM_tgt=cos(e, centroid), SIM_src=cos(e, e_src))
    (OUT / 'ablation_per_clip.json').write_text(json.dumps(per, ensure_ascii=False, indent=1))
    summary = {'subset_numbers': [p['number'] for p in per], 'n': len(per),
               'source_SIM_tgt': {'mean': float(np.mean([p['source']['SIM_tgt'] for p in per])),
                                  'std': float(np.std([p['source']['SIM_tgt'] for p in per]))}}
    for name, *_ in SETTINGS:
        summary[name] = {k: {'mean': float(np.mean([p[name][k] for p in per])), 'std': float(np.std([p[name][k] for p in per]))}
                         for k in ('SIM_tgt', 'SIM_src', 'F0_RMSE_cents', 'VUV_error')}
    (OUT / 'ablation_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    log(stage='ablation_done', **{k: v for k, v in summary.items() if k != 'subset_numbers'})
    if ablation_only:
        return
    path = OUT / 'predict_features.json'
    data = json.loads(path.read_text())
    for d in data:
        e_out, e_src = models.embed(decode(LAB / d['output'])), models.embed(decode(LAB / d['vocal']))
        d.update(SIM_tgt=cos(e_out, centroid), SIM_src=cos(e_out, e_src), src_SIM_tgt=cos(e_src, centroid))
        log(stage='embed', number=d['number'], SIM_tgt=round(d['SIM_tgt'], 4))
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    analyse(data)


def auc(pos, neg):
    """P(score_pos > score_neg) with ties counted 1/2 (Mann-Whitney)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def analyse(data):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    names = ['SIM_tgt', 'SIM_src', 'src_SIM_tgt', 'f0_median_hz', 'f0_p95_hz', 'voiced_ratio',
             'unvoiced_energy_ratio', 'lowfreq_ratio_mix', 'seconds']
    target = OUT / 'target_f0.json'
    if target.exists():  # pitch distance to the target speaker's speech (analysis/target_f0.py)
        ref = json.loads(target.read_text())['f0_median_hz']
        for d in data:
            d['pitch_offset_semitones'] = abs(12 * np.log2(max(d['f0_median_hz'], 1e-6) / ref))
        names.append('pitch_offset_semitones')
    y = np.array([d['accepted'] for d in data])
    X = np.array([[d[n] for n in names] for d in data])
    single = {}
    for j, n in enumerate(names):
        a = auc(X[y, j], X[~y, j])
        single[n] = {'AUC_accept_higher': round(a, 3), 'median_accepted': round(float(np.median(X[y, j])), 4),
                     'median_rejected': round(float(np.median(X[~y, j])), 4)}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    groups = {'all_features': names, 'objective_without_SIM': [n for n in names if 'SIM' not in n],
              'SIM_only': ['SIM_tgt', 'SIM_src']}
    combined = {}
    for g, cols in groups.items():
        idx = [names.index(c) for c in cols]
        s = cross_val_score(model, X[:, idx], y, cv=cv, scoring='roc_auc')
        combined[g] = {'AUC_mean': round(float(s.mean()), 3), 'AUC_std': round(float(s.std()), 3), 'features': cols}
    result = {'n': len(data), 'accepted': int(y.sum()), 'rejected': int((~y).sum()),
              'single_feature': single, 'logistic_regression_5fold_x20': combined}
    (OUT / 'predict_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=1))
    log(stage='predict_done', **result)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else 'prepare'
    OUT.mkdir(parents=True, exist_ok=True)
    if what == 'analyse':
        analyse(json.loads((OUT / 'predict_features.json').read_text()))
    elif what == 'prepare':
        models = Models()
        ablation_prepare(models)
        predict_prepare(models)
        log(stage='prepare_done')
    elif what in ('embed', 'embed-ablation'):
        models = Models(speaker=True)
        centroid, ref = target_reference(models)
        (OUT / 'target_reference.json').write_text(json.dumps(ref, ensure_ascii=False, indent=1))
        log(stage='reference', n=ref['n'], within=round(ref['within_reference_sim_mean'], 4), device=DEVICE)
        embed_all(models, centroid, ablation_only=(what == 'embed-ablation'))


if __name__ == '__main__':
    main()
