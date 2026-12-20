#!/bin/bash
# 唯一入口：下载 → 副歌 → 分离人声 → RVC 换声（推理），以及 Applio 训练 CLI（applio 子命令）。用法见 README.md。
#   - 三个 Python 环境用环境变量指定（默认是项目内的 .venv 目录）；
#   - `applio` 子命令调用 engine/core.py（Applio 6d5d9511：预处理 / 特征提取 / 训练 / 建索引）。
set -euo pipefail
LAB="$(cd "$(dirname "$0")" && pwd)"
ENGINE="$LAB/engine"
export PATH="/opt/homebrew/bin:$PATH"

# 三个隔离的环境（依赖互相冲突：audio-separator 与 Applio 要求的 torch / librosa 版本不同），见 requirements/。
PY_DOWNLOAD="${PY_DOWNLOAD:-$LAB/.venv/bin/python}"               # 下载 / 切副歌 / 歌词 / 歌库
PY_SEPARATION="${PY_SEPARATION:-$LAB/.venv-separation/bin/python}" # 人声分离（audio-separator + ONNX Runtime）
PY_ENGINE="${PY_ENGINE:-$ENGINE/.venv/bin/python}"                 # RVC 推理与训练（torch + faiss）

export APPLIO_ROOT="$ENGINE"
export APPLIO_CONFIG_DIR="$ENGINE/config"
export APPLIO_LOGS_DIR="${APPLIO_LOGS_DIR:-$LAB/.cache/applio-logs}"
export XDG_CACHE_HOME="$LAB/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONUNBUFFERED=1

need() {
  if [[ ! -x "$1" ]]; then
    printf 'Python interpreter not found: %s\n按 README.md「运行流水线」一节建好对应环境，或用 %s=/path/to/python 指定。\n' "$1" "$2" >&2
    exit 2
  fi
}

COMMAND="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$COMMAND" in
  download) PYTHON="$PY_DOWNLOAD"; VAR=PY_DOWNLOAD; SCRIPT=collect.py ;;
  request) PYTHON="$PY_DOWNLOAD"; VAR=PY_DOWNLOAD; SCRIPT=request_songs.py ;;
  danmaku) PYTHON="$PY_DOWNLOAD"; VAR=PY_DOWNLOAD; SCRIPT=song_danmaku.py ;;
  cut) PYTHON="$PY_DOWNLOAD"; VAR=PY_DOWNLOAD; SCRIPT=cut_choruses.py ;;
  lyrics) PYTHON="$PY_DOWNLOAD"; VAR=PY_DOWNLOAD; SCRIPT=lyrics.py ;;
  catalog) PYTHON="$PY_DOWNLOAD"; VAR=PY_DOWNLOAD; SCRIPT=finalize.py ;;
  package-vocals) PYTHON="$PY_SEPARATION"; VAR=PY_SEPARATION; SCRIPT=finalize_vocals.py ;;
  backing) PYTHON="$PY_SEPARATION"; VAR=PY_SEPARATION; SCRIPT=separate_backing.py ;;
  separate) PYTHON="$PY_SEPARATION"; VAR=PY_SEPARATION; SCRIPT=separate_vocals.py ;;
  stems) PYTHON="$PY_SEPARATION"; VAR=PY_SEPARATION; SCRIPT=separate_stems.py ;;
  convert) PYTHON="$PY_ENGINE"; VAR=PY_ENGINE; SCRIPT=convert_dafeiyu.py ;;
  library|review|install|uninstall|backing-install)
    PYTHON="$PY_DOWNLOAD"; VAR=PY_DOWNLOAD; SCRIPT=library.py; set -- "$COMMAND" "$@" ;;
  applio)
    # Applio 训练 / 工具 CLI：run.sh applio preprocess|extract|train|index|model_information ... --help
    # 训练实验目录（切片、特征、检查点、索引）放 training/runs/<模型名>/。
    need "$PY_ENGINE" PY_ENGINE
    export APPLIO_LOGS_DIR="$LAB/training/runs"
    mkdir -p "$APPLIO_LOGS_DIR"
    cd "$ENGINE"
    exec "$PY_ENGINE" "$ENGINE/core.py" "$@" ;;
  test) need "$PY_ENGINE" PY_ENGINE; cd "$LAB"; exec "$PY_ENGINE" -m unittest discover -s tools/tests -v ;;
  doctor|status|pipeline|use-model|help|--help|-h)
    PYTHON="$PY_DOWNLOAD"; VAR=PY_DOWNLOAD; SCRIPT=workflow.py; set -- "$COMMAND" "$@" ;;
  *) printf 'Unknown command: %s\n' "$COMMAND" >&2; exit 2 ;;
esac
need "$PYTHON" "$VAR"
exec "$PYTHON" "$LAB/tools/$SCRIPT" "$@"
