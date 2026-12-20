# 面向真实混音场景的低资源歌声转换：检索增强级联框架与输入分布影响分析

深度学习课程设计（2026 秋）。用 45 分钟目标说话人语音（Breeze-TTS-2 合成，无歌唱）训练 RVC v2 模型（Applio，A100，30 epoch），
再通过“副歌定位 → 上下文分离 → 边界修整 → 检索增强转换 → 一致性验证”的级联流水线，把真实流行歌曲的副歌批量转换为目标说话人的歌声。
共完成 189 段转换，其中 100 段通过人工主观验收。

<p align="center">
  <a href="https://guofan1224.github.io/low-resource-svc/"><b>🔊 在线试听 Demo</b></a> ·
  <a href="docs/2026439051-何国繁.pdf"><b>📄 技术报告（PDF）</b></a> ·
  <a href="docs/技术报告.md">报告 Markdown 版</a>
</p>

## 效果示例

<p align="center"><img src="results/figures/f5_example.png" width="860" alt="《起风了》副歌转换示例"></p>

以《起风了》副歌为例（实测数据）：

- **(a)→(b)**：上下文分离去掉了伴奏的宽带能量，只保留人声的谐波结构。
- **(b)→(c)**：转换后谐波更干净、更规整，与目标说话人的相似度从 0.811 升到 **0.951**。
- **(e)**：转换结果（蓝线）的基频几乎完全贴合原唱（橙线），旋律被原样保留。
- **(d)**：不分离、直接转换混音时，开头的伴奏也被转成了“人声”，整段基频误差从 71 音分升到 **169 音分**，这说明分离前端是必要的。

**试听（12 s 片段）**：在 [在线 Demo 页](https://guofan1224.github.io/low-resource-svc/) 可直接播放；音频文件也可单独下载：

| ① 原曲混音 | ② 分离人声 | ③ 转换结果（α = 0.5） | ④ 最终成品（转换人声 + 伴奏） |
|---|---|---|---|
| [1_mix.mp3](docs/demo/157/1_mix.mp3) | [2_vocal_separated.mp3](docs/demo/157/2_vocal_separated.mp3) | [3_converted_a0.5.mp3](docs/demo/157/3_converted_a0.5.mp3) | [4_cover_with_backing.mp3](docs/demo/157/4_cover_with_backing.mp3) |

消融对照：[α = 0](docs/demo/157/5_converted_a0.0.mp3) · [α = 1.0](docs/demo/157/6_converted_a1.0.mp3) · [不分离直接转换](docs/demo/157/7_no_separation_a0.5.mp3)

> 试听片段为 12 秒节选，仅用于学术研究展示，歌曲版权归原权利人所有。示例图由 `analysis/make_example_figure.py` 生成。

## 主要结果（均可由 `results/` 复现）

| 指标 | 结果 |
|---|---|
| 转换规模 | 194 首采集，189 段副歌（107.8 分钟）完成转换，189/189 通过格式/解码/时长检查 |
| 推理速度（Apple M2，MPS） | RTF 中位 0.547，整体 1.6× 实时 |
| 时长一致性 | 输出与输入时长差 ≤ 0.011 ms（350 ms 尾部保护垫吸收了 RVC 10～80 ms 的帧对齐损失） |
| 分离一致性 | 106 条最小二乘重构残差中位 −85.5 dB，全部 < −80 dB |
| 响度归一 | −23.4～−16.1 LUFS → −18.5～−17.9 LUFS（目标 −18，误差 ≤ 0.5 LU） |
| 主观验收 | 总通过率 52.9%；模型不变、只改输入筛选：34% → 71%（χ²(4) = 13.03，p = 0.011） |
| 客观质量（n = 10） | 目标说话人相似度 0.762 → 0.960；检索率 0 → 1：相似度↑、源泄漏↓（9/10，p = 0.021）；不分离时基频误差 61 → 202 音分 |
| 验收预测（n = 189） | 仅用输入侧声学特征的逻辑回归 AUC = 0.703 ± 0.074；输出相似度几乎无预测力（AUC 0.55） |

## 目录

```
run.sh                       统一入口（下载 / 切副歌 / 分离 / 换声 / 歌词 / 伴奏 / 入库 + applio 训练 CLI）
tools/                       级联流水线
  collect.py request_songs.py   数据采集（平台榜单 / 用户请求清单）
  cut_choruses.py               结构化定位：平台弱标注 → 歌词句边界对齐；pychorus 兜底；人工覆盖
  separate_vocals.py            上下文分离（MDX-Net，±2 s）+ 能量驱动边界修整（起点 / 尾部 / 间奏）
  convert_dafeiyu.py            检索增强转换 + 质检 + 参数签名 + 断点续跑
  lyrics.py                     LRC 歌词按副歌切段对齐
  separate_backing.py           伴奏轨 + 最小二乘一致性验证
  library.py                    响度归一（EBU R128）与验收入库
  separate_stems.py             任意片段的人声 / 伴奏两轨分离
  song_danmaku.py               从应用日志中提取用户请求
  finalize.py finalize_vocals.py   批量素材的校验与打包
  workflow.py common.py         编排、路径、模型哈希校验
  tests/                        单元测试
engine/                      RVC 训练与推理引擎：Applio @ 6d5d9511（MIT License），未修改
  rvc/train/ core.py            预处理、特征提取、对抗训练、索引构建
  rvc/infer rvc/lib ...         推理
models/                      模型元数据（权重不入库，见 models/README.md）
  dafeiyu-v2-a100-40k_30e_2490s/release.json  model-card.json（检查点结构、参数量、索引信息）
results/
  records/                     运行记录（已去除用户身份信息和临时下载链接）
  objective/                   客观评测结果（消融、验收预测）
  tables/                      统计结果
  figures/                     报告用图
analysis/
  summarize_results.py         汇总统计（只用标准库）
  run_objective_eval.py        客观评测（说话人相似度、基频误差、AUC）
  target_f0.py                 目标说话人基频分布
  fill_report_tables.py        生成报告表 4、表 7
  make_example_figure.py       README 效果示例图（频谱 + 基频）
  make_figures.py              报告用图（需 matplotlib）
docs/                        技术报告（Markdown / PDF）与在线试听页（index.html、demo/）
AI翻唱/                       运行时工作区（歌单 / 单曲 / 成品 / 歌库），音频不入库
```

## 复现

```bash
python3 analysis/summarize_results.py     # → results/tables/
python analysis/make_figures.py            # → results/figures/（需要 matplotlib）

# 客观评测：需要本地工作区中的音频、模型权重与 WavLM-Base-Plus-SV（WAVLM_DIR），
# 目标说话人参考语音放在 REFERENCE_DIR（默认 AI翻唱/reference/）
engine/.venv/bin/python analysis/run_objective_eval.py prepare   # 换声 + RMVPE 基频 + 声学特征
engine/.venv/bin/python analysis/run_objective_eval.py embed     # 说话人相似度 + AUC / 交叉验证 → results/objective/
engine/.venv/bin/python analysis/target_f0.py                     # 目标说话人基频分布
engine/.venv/bin/python analysis/make_example_figure.py 157 0 12   # 效果示例图
python3 analysis/fill_report_tables.py
```

## 运行流水线

仓库不包含 Python 环境与模型权重。三个环境的依赖互相冲突，需要分开安装（版本见 `requirements/`）：

| 环境 | 用途 | 依赖文件 | `run.sh` 默认路径 / 环境变量 |
|---|---|---|---|
| 下载与切段 | collect / cut / lyrics / library | `requirements/download.txt` | `.venv/` 或 `PY_DOWNLOAD` |
| 人声分离 | separate / backing | `requirements/separation.txt` | `.venv-separation/` 或 `PY_SEPARATION` |
| RVC 推理与训练 | convert / applio / test | `engine/requirements-engine.txt` | `engine/.venv/` 或 `PY_ENGINE` |

还需要 ffmpeg/ffprobe，以及 `models/README.md` 中列出的权重。下载歌曲和歌词走本地代理 `127.0.0.1:7890`（`PROXIES` 常量）。

```bash
bash run.sh doctor                                         # 自检：ffmpeg、三个环境、模型
bash run.sh applio preprocess --model-name <名称> --dataset-path <音频目录> --sample-rate 40000
bash run.sh applio extract    --model-name <名称> --sample-rate 40000 --f0-method rmvpe --embedder-model contentvec
bash run.sh applio train      --model-name <名称> --sample-rate 40000 --total-epoch 30 --save-every-epoch 10 --vocoder HiFi-GAN
bash run.sh use-model --pth <.pth> --index <.index> --name <版本名>        # 发布模型（记录 SHA-256）
bash run.sh pipeline --input 某首歌.mp3 --title 晴天 --lyrics-query "晴天 周杰伦"   # 单首：分离 → 转换 → 歌词
bash run.sh pipeline --numbers 1,2,7                       # 歌单中的指定歌曲
bash run.sh convert --input 干声.wav --index-rate 0.75 --output AI翻唱/ablation/ir075   # 消融：换参数必须换输出目录
```

## 参考与代码来源

- RVC：RVC-Project/Retrieval-based-Voice-Conversion-WebUI；Applio（IAHispano，MIT License），提交 `6d5d9511`
- 模型：VITS（Kim et al., ICML 2021）、HiFi-GAN（Kong et al., NeurIPS 2020）、NSF（Wang et al., TASLP 2020）、ContentVec（Qian et al., ICML 2022）、RMVPE（Wei et al., Interspeech 2023）、Faiss（Johnson et al.）、WavLM（Chen et al., JSTSP 2022）
- 分离：UVR-MDX-NET-Voc_FT（KUIELab-MDX-Net, Kim et al., 2021；UVR 项目），python-audio-separator
- 副歌检测：pychorus；响度：EBU R128 / ITU-R BS.1770（ffmpeg loudnorm）
- 训练语音：Breeze-TTS-2 合成；测试数据：网易云音乐公开接口（仅研究用途，仅提供 12 s 示例片段）

除上述开源项目外，`tools/` 与 `analysis/` 中的代码为本项目编写。
