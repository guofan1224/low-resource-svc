三个环境依赖互相冲突（audio-separator 与 Applio 要求的 torch/librosa 版本不同），需分别安装：

- `download.txt`  → `.venv/`（或用 `PY_DOWNLOAD` 指定解释器）
- `separation.txt` → `.venv-separation/`（`PY_SEPARATION`）
- RVC 推理与训练 → `engine/.venv/`（`PY_ENGINE`），依赖见 `../engine/requirements-engine.txt`（Applio 原文件；实验所用为 torch 2.11.0、faiss-cpu 1.14.3、transformers 5.13.1）

示例：`uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements/download.txt`
