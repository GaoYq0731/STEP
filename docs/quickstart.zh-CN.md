# STEP 中文快速入门

STEP 采用 [MIT 许可证](../LICENSE)。

公开版提供训练、评估和 LAMMPS 模型导出。FC 普通版和 UVU 加速版使用同一套命令。

## 安装

在独立的 Python 环境中进入包含 `pyproject.toml` 的源码根目录。需要 Python 3.10 或更新版本。GPU 用户可先安装适配设备的 PyTorch。

```sh
python -m pip install .
python -m step --help
```

## 训练

[合成示例](../examples/synthetic/config.yaml) 用 10 个铁原子对结构进行训练和验证，另有 3 个测试结构。标签来自简谐键和自旋相互作用模型。示例在 CPU 上训练两轮，仅用于验证流程。

```sh
python -m step train --config examples/synthetic/config.yaml --output-dir results/fc
python -m step train --config examples/synthetic/config.yaml --edge-tp uvu --output-dir results/uvu
```

第一条使用默认的 `fc`，第二条改用 `uvu`。也可以在 YAML 的 `model` 下设置 `edge_tp: uvu`。两种架构可以复用训练图，权重形状不同，切换后要重新训练。实际速度和显存占用取决于体系与设备。

训练会自动建图，再次训练会核对数据内容及配置。换数据、元素顺序、截断半径或标签映射后请指定新的图目录。每次训练使用新的输出目录。用 `best_model.pth` 评估和导出，用 `last_checkpoint.pth` 续训。

也可先用 `python -m step preprocess --config examples/synthetic/config.yaml` 单独建图，再给训练命令加 `--preprocessed`，直接读取图目录。建图半径 `data.graph_cutoff` 默认等于模型截断半径 `model.cutoff`，也可以更大。建图半径会影响平均邻居数，复现实验时请同时核对这两个值。

## 评估

```sh
python -m step evaluate --model results/fc/best_model.pth --input examples/synthetic/test.extxyz --output results/fc/metrics.json --plot results/fc/parity.png
```

评估自动识别架构。结果包含每原子能量、原子力以及可用的磁力和维里张量的平均绝对误差、均方根误差和计数。省略 `--output` 可直接查看结果。上面的命令会同时保存 600 dpi PNG 和 PDF，省略 `--plot` 可跳过绘图。JSON 使用 eV 系列单位，终端和图中误差使用 meV 系列单位。

`--input` 也可以指定测试集的图目录。用 `--batch-size` 设置批大小，`--num-workers` 设置读图进程数。磁力投影默认沿用训练设置，可用 `--project-magnetic-forces` 开启或 `--no-project-magnetic-forces` 关闭。也可以使用[评估配置](../configs/evaluate.yaml)运行 `python -m step evaluate --config configs/evaluate.yaml`。

## LAMMPS 导出

```sh
python -m step export-lammps --model results/fc/best_model.pth --output results/fc.pt --report results/export.json
```

程序将模型导出为 TorchScript，并在多种图上核对能量和梯度。实际运行需要另外准备兼容的 LAMMPS 接口和 LibTorch 环境。详见[导出说明](export.md)。

## 使用自己的数据

参考[示例配置](../configs/example.yaml)和[训练文档](training.md)。训练和评估需要每个结构的总能量、每个原子的力和三分量磁矩。非磁性位点填写零向量。磁力和晶胞标签可选。没有维里标签时将 `cell_label_kind` 设为 `none`。

YAML 内的路径相对配置文件解析，命令行路径相对当前工作目录解析。示例模型和对应的导出文件仅供流程测试，不能用于实际材料模拟。
