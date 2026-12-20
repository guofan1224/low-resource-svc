"""Paths and manifests shared by the song workflow (standard library only)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]          # project root (rvc-ai-cover/)
TOOLS = LAB / 'tools'                               # scripts only
ENGINE = LAB / 'engine'                             # RVC inference engine (trimmed Applio)
MODELS = LAB / 'models'                             # published voice model + separation model
CACHE = LAB / '.cache'
ACTIVE_MODEL = MODELS / 'active-model.json'
OUTPUT = LAB / 'AI翻唱'
SONGS = OUTPUT / '歌单'                              # batch chart songs: originals/ chorus/ vocals/ metadata/ ...
SINGLES = OUTPUT / '单曲'                            # local songs: 单曲/<歌名>/
RESULTS = OUTPUT / '成品'                            # 成品/<模型版本>/ wav mp3 results.json
LIBRARY = OUTPUT / '歌库'                            # songs the live stream sings: only what `run.sh install` put there
ROOT = SONGS                                        # data root used by the batch scripts
APP = ENGINE                                        # kept for older call sites


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_active_model():
    spec = json.loads(ACTIVE_MODEL.read_text())
    for kind in ('model', 'index'):
        path = (LAB / spec[kind]['path']).resolve()
        if not path.is_relative_to(MODELS.resolve()):
            raise ValueError(f'{kind} must be a file under models/')
        if not path.is_file() or sha256(path) != spec[kind]['sha256']:
            raise ValueError(f'Published {kind} is missing or has a different SHA-256: {path}')
    return spec


def run_signature(spec, parameters):
    return {'model_sha256': spec['model']['sha256'],
            'index_sha256': spec['index']['sha256'], 'parameters': parameters,
            'pipeline_version': 1}


def reusable_result(row, item, out, signature):
    if row.get('source_sha256') != item['format']['sha256'] or row.get('signature') != signature:
        return False
    return all((out / row[kind]).is_file()
               and sha256(out / row[kind]) == row.get(f'{kind}_sha256')
               for kind in ('wav', 'mp3'))


def safe_name(text, limit=120):
    import re
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]', '_', str(text)).strip()[:limit]
