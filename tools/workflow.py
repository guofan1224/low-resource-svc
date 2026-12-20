#!/usr/bin/env python3
"""Song workflow: download → chorus cut → vocal separation → Dafeiyu RVC conversion (inference only)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

from common import (ACTIVE_MODEL, ENGINE, LAB, LIBRARY, MODELS, SINGLES, SONGS,
                    load_active_model, safe_name, save_json, sha256)


def call(*args):
    subprocess.run(['bash', str(LAB / 'run.sh'), *map(str, args)], check=True)


def status(doctor=False):
    spec = load_active_model()
    training = spec.get('training', {})
    vocals = SONGS / 'metadata/vocals.json'
    data = {'release': spec['release'], 'epoch': training.get('epoch'),
            'step': training.get('step'), 'model_sha256': spec['model']['sha256'],
            'index_sha256': spec['index']['sha256'],
            'vocals': len(json.loads(vocals.read_text())) if vocals.exists() else 0,
            '歌库': str(LIBRARY) if LIBRARY.exists() else None,
            '歌库歌数': len(json.loads((LIBRARY / 'results.json').read_text())) if (LIBRARY / 'results.json').exists() else 0}
    if doctor:
        for executable in ('ffmpeg', 'ffprobe'):
            path = shutil.which(executable)
            if not path:
                raise SystemExit(f'{executable} missing from PATH')
            data[executable] = path
        # Interpreters are not shipped with the project: run.sh reads PY_DOWNLOAD / PY_SEPARATION / PY_ENGINE.
        checks = [
            (Path(os.environ.get('PY_DOWNLOAD', LAB / '.venv/bin/python')),
             'import requests, librosa, pychorus; print("download/cut OK")'),
            (Path(os.environ.get('PY_SEPARATION', LAB / '.venv-separation/bin/python')),
             'import audio_separator, onnxruntime, soundfile; print("separation OK")'),
            (Path(os.environ.get('PY_ENGINE', ENGINE / '.venv/bin/python')),
             'import torch, faiss; from rvc.infer.infer import VoiceConverter; print("inference OK; MPS="+str(torch.backends.mps.is_available()))'),
        ]
        data['environments'] = []
        for python, code in checks:
            result = subprocess.run([str(python), '-c', code], cwd=ENGINE, text=True, capture_output=True)
            if result.returncode:
                raise SystemExit(f'{python}: {result.stderr[-2000:]}')
            data['environments'].append(result.stdout.strip())
        required = [MODELS / 'separation/UVR-MDX-NET-Voc_FT.onnx',
                    ENGINE / 'rvc/models/predictors/rmvpe.pt',
                    ENGINE / 'rvc/models/embedders/contentvec/pytorch_model.bin']
        for path in required:
            if not path.is_file():
                raise SystemExit(f'Required model missing: {path}')
        data['required_models'] = 'OK'
    print(json.dumps(data, ensure_ascii=False, indent=2))


def use_model(pth, index, release):
    """Copy a trained .pth/.index pair into models/<release>/ and make it the active model."""
    pth, index = pth.resolve(strict=True), index.resolve(strict=True)
    if pth.suffix != '.pth' or index.suffix != '.index':
        raise SystemExit('--pth must be a .pth file and --index an .index file')
    release = safe_name(release or pth.stem)
    folder = MODELS / release
    folder.mkdir(parents=True, exist_ok=True)
    spec = {'release': release, 'published_at': datetime.now(timezone.utc).isoformat()}
    for kind, source in (('model', pth), ('index', index)):
        target = folder / source.name
        if source != target.resolve():
            if target.exists() and sha256(target) != sha256(source):
                raise SystemExit(f'{target} already exists with different content; pick another --name')
            shutil.copy2(source, target)
        spec[kind] = {'path': str(target.relative_to(LAB)), 'sha256': sha256(target),
                      'bytes': target.stat().st_size, 'source': str(source)}
    save_json(folder / 'release.json', spec)
    save_json(ACTIVE_MODEL, spec)
    load_active_model()
    print(json.dumps({'event': 'active_model', 'release': release,
                      'output': f'AI翻唱/成品/{release}/'}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    for name in ('status', 'doctor', 'help'):
        sub.add_parser(name)
    pipeline = sub.add_parser('pipeline', help='Separate and convert the 歌单 collection or a local song')
    source = pipeline.add_mutually_exclusive_group()
    source.add_argument('--numbers', help='Selected collection numbers; default all')
    source.add_argument('--input', type=Path, help='Local song mix: separate into 单曲/<歌名>/ then convert')
    pipeline.add_argument('--title', help='Song name for --input (default: input file name)')
    pipeline.add_argument('--lyrics-query', help='Lyrics search words for --input, e.g. "晴天 周杰伦"')
    pipeline.add_argument('--pitch', type=int, help='Semitones, e.g. 2 (results go to a separate --output)')
    pipeline.add_argument('--download', action='store_true', help='Collect songs and cut choruses first')
    pipeline.add_argument('--target', type=int, default=50)
    pipeline.add_argument('--force', action='store_true')
    model = sub.add_parser('use-model', help='Install a trained .pth + .index as the active model')
    model.add_argument('--pth', type=Path, required=True)
    model.add_argument('--index', type=Path, required=True)
    model.add_argument('--name', help='Release name (default: .pth file name)')
    args = parser.parse_args()
    if args.command in ('status', 'doctor'):
        status(args.command == 'doctor')
    elif args.command == 'use-model':
        use_model(args.pth, args.index, args.name)
    elif args.command == 'pipeline':
        if args.input and args.download:
            parser.error('--input and --download cannot be combined')
        if args.title and not args.input:
            parser.error('--title requires --input')
        if args.target < 1:
            parser.error('--target must be positive')
        force = ['--force'] if args.force else []
        pitch = []
        if args.pitch:
            spec = load_active_model()
            pitch = ['--pitch', args.pitch]
        if args.input:
            source = args.input.resolve(strict=True)
            title = safe_name(args.title or source.stem)
            vocal = SINGLES / title / '人声.wav'
            call('separate', '--input', source, '--output', vocal, *force)
            if args.pitch:
                pitch += ['--output', SINGLES / title / f"{spec['release']}-pitch{args.pitch:+d}"]
            call('convert', '--input', vocal, '--title', title, *pitch, *force)
            query = ['--query', args.lyrics_query] if args.lyrics_query else []
            try:  # lyrics are a bonus for a local song; the search can miss
                call('lyrics', '--single', title, *query)
            except subprocess.CalledProcessError:
                print(f'歌词没拉到，可以手动：run.sh lyrics --single {title} --query "歌名 歌手" 或 --id <网易云ID>')
        else:
            if args.download:
                call('download', '--target', args.target)
                call('cut', '--target', args.target)
            selection = ['--numbers', args.numbers] if args.numbers else []
            call('separate', *selection, *force)
            if args.pitch:
                pitch += ['--output', LAB / 'AI翻唱/成品' / f"{spec['release']}-pitch{args.pitch:+d}"]
            call('convert', *selection, *pitch, *force)
            call('lyrics', *selection, *pitch[2:])
            # 伴奏（12-01）：只做这次选中的（整个歌单 170 多首分一遍要两小时，没给 --numbers 就跳过）
            if selection and not args.pitch:
                call('backing', *selection, *force)
            elif not selection:
                print('伴奏没做（没给 --numbers）：要的话 run.sh backing --numbers ... 或 --library')
    else:
        parser.print_help()
        print('\nrun.sh download | cut | separate | convert | lyrics | catalog | package-vocals'
              ' | backing | pipeline | use-model | status | doctor | library | install | uninstall | backing-install'
              ' | applio (preprocess | extract | train | index ...) | test')


if __name__ == '__main__':
    main()
