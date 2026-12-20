# 模型权重（不入库）

| 文件 | 放置位置 | 大小 | SHA-256 / 来源 |
|---|---|---|---|
| 目标说话人 RVC 模型 | `models/dafeiyu-v2-a100-40k_30e_2490s/dafeiyu-v2-a100-40k_30e_2490s.pth` | 55 MB | `472c05d0…a8ccc1`（见 active-model.json）；本项目训练产物，未公开 |
| 检索索引 | `models/dafeiyu-v2-a100-40k_30e_2490s/dafeiyu-v2-a100-40k.index` | 433 MB | `5b4e2260…9a166b439`；本项目训练产物，未公开 |
| 人声分离 | `models/separation/UVR-MDX-NET-Voc_FT.onnx` | 67 MB | `534b2070…ecce111`；audio-separator 首次运行自动下载（UVR 项目） |
| 内容编码器 | `engine/rvc/models/embedders/contentvec/pytorch_model.bin` | 378 MB | Applio 预置资源（Hugging Face IAHispano/Applio） |
| 基频模型 | `engine/rvc/models/predictors/rmvpe.pt` | 181 MB | 同上 |
| 训练底模（仅训练） | `engine/rvc/models/pretraineds/hifi-gan/` | — | `run.sh applio train` 启动时由 Applio 自动下载 |

`convert` 前会按 `active-model.json` 校验 `.pth` 与 `.index` 的 SHA-256，不一致就拒绝运行。
`model-card.json` 是从检查点与索引中实际读出的结构信息（配置、各模块参数量、IVF 参数）。
