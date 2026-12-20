# engine：RVC 训练与推理引擎

使用 [IAHispano/Applio](https://github.com/IAHispano/Applio)（MIT License）提交 `6d5d9511` 的 `rvc/` 包与 `core.py`，代码未修改，未包含其图形界面：

- `rvc/train/`：预处理、特征提取、对抗训练、检索索引构建（`core.py preprocess|extract|train|index`）
- `rvc/infer` `rvc/lib` `rvc/configs` `rvc/realtime`：推理
- `assets/config_template.json`、`config/config.json`：Applio 配置

模型权重（ContentVec、RMVPE、预训练底模）不随仓库分发，见 `../models/README.md`。统一通过 `../run.sh convert` / `../run.sh applio ...` 调用。
