# 13_模型评估与比较

这个文件夹是一份可独立运行的操作。输入数据已经复制到本目录，代码不会读取其他操作目录的数据或模块。

## 本地输入

- `train_original.csv`
- `test_encoded.csv`
- `input_08_metrics.csv`
- `input_08_predictions.csv`
- `input_09_metrics.csv`
- `input_09_predictions.csv`
- `input_10_metrics.csv`
- `input_10_predictions.csv`
- `input_11_metrics.csv`
- `input_11_predictions.csv`
- `input_12_metrics.csv`
- `input_12_predictions.csv`

## 单独运行

使用已安装依赖的 Python，进入本文件夹执行：

```powershell
python run.py
```

若未安装依赖，先执行 `python -m pip install -r requirements.txt`。也可以使用项目环境的 Python，通过绝对路径运行本文件夹的 `run.py`；无论从哪里启动，都只读写本文件夹。

## 查看输出

- `结果说明.md`：本步骤的方法和实际结果。
- 本目录 CSV：输入副本及处理结果。
- `plots/`：图片（有图的步骤）。
- `tables/`：辅助统计和验证表。
- `models/`：已训练模型（模型训练步骤）。
- `run_manifest.json`：实际输入校验值、行列数和运行依赖版本。
- `input_sources.json`：由总入口复制输入时记录的来源路径，仅用于溯源，不用于读取数据。

上游数据改变后，需要用项目总入口重新准备本步骤及后续步骤的数据副本。单独运行本文件夹时使用已有的本地快照。
