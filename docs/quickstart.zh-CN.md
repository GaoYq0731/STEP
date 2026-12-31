# STEP 0.2.0 中文快速入门

STEP 采用 [MIT 许可证](../LICENSE)。

STEP 支持 PyTorch 和 JAX 训练、评估、JAX-MD 动力学及 LAMMPS 导出。FC 和 UVU 使用同一套命令。

## 安装

从 [v0.2.0 发布页](https://github.com/GaoYq0731/STEP/releases/tag/v0.2.0) 下载并解压源码，在独立的 Python 环境中进入包含 `pyproject.toml` 的目录。需要 Python 3.10 或更新版本。GPU 用户可先安装适配设备的 PyTorch。

```sh
python -m pip install .
python -m step --version
python -m step --help
```

## 选择计算后端

训练和评估默认使用 PyTorch。已有配置可以继续使用，无需安装 JAX。三种用法共用同一个主分支。

| 后端 | 从源码安装 | 训练和评估命令的附加参数 |
| --- | --- | --- |
| PyTorch（默认） | `python -m pip install .` | 可省略，也可指定 `--backend torch` |
| JAX | `python -m pip install ".[jax]"` | `--backend jax` |
| JAX + cuEquivariance | [按 CUDA 版本安装对应算子](jax-md.md#cuequivariance) | `--backend jax --tp-backend cueq` |

PyTorch 默认以 `float32` 训练，JAX 默认以 `float64` 训练。比较速度和精度时，请用 `--dtype` 显式指定相同精度。
需要复现合并前的纯 PyTorch 代码时，可下载 [`pytorch-original` 标签对应的源码](https://github.com/GaoYq0731/STEP/tree/pytorch-original)。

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

## JAX-SMD 接口

安装 `python -m pip install -e ".[jax]"` 后，已有 STEP v3 检查点可直接用于自旋与原子耦合动力学。以示例的 10 Å 周期立方盒为例，先加载一次势函数，每步传入位置 `R`（Å）和磁矩 `M`（μB）。

```python
from ase.io import read
from jax_md import space
from step.jax_smd import load_potential

atoms = read("examples/synthetic/test.extxyz", index=0)
displacement, _ = space.periodic(10.0)
potential = load_potential("results/fc/best_model.pth", atoms.get_chemical_symbols(), displacement)
R, M = atoms.positions, atoms.arrays["magnetic_moment"]
E, F, Fm = potential(R, M)
```

两个输入的形状均为 `(N, 3)`。返回总能量、原子力和未投影磁力，积分由调用方处理。周期体系需满足最小镜像条件。可选参数 `neighbor=` 接收当前的 JAX-MD 邻居表。

## JAX 训练和 JAX-MD

在源码根目录执行以下命令。JAX 训练默认使用双精度。若已有单精度图，重新从原始数据建双精度图时请在 YAML 中指定新的 `processed_dir`。

```sh
python -m pip install -e ".[jax,dev]"
python -m step train --config examples/synthetic/config.yaml --backend jax --output-dir results/jax
python -m step evaluate --backend jax --verify-torch --model results/jax/best_model.pth --input examples/synthetic/test.extxyz --output results/jax/precision.json
python -m step md --model results/jax/best_model.pth --input examples/synthetic/test.extxyz --steps 100 --dt-fs 0.5 --temperature-K 300 --output results/jax/nve.extxyz
```

在 Windows 上，如果导入 JAX-MD 0.2.29 时提示缺少 `jaxlib.mlir._mlir_libs._triton_ext`，可以在当前环境执行 `python -m pip install "jax-md==0.2.28"`，再用 `python -m step md --help` 检查能否正常导入。

两个后端共用 STEP v3 检查点。训练对照时请保持数据、随机种子、模型、批大小和精度一致。PyTorch 训练默认使用单精度，加 `--dtype float64` 可切换为双精度。评估默认沿用检查点精度。`--verify-torch` 会比较逐原子能量、总能量、原子力、磁力和维里张量，在 JSON 的 `jax_vs_torch.max_abs_error` 中给出最大绝对差。训练梯度、参数更新及短轨迹对照可用以下命令复验。

```sh
python -m pytest -q -s tests/test_jax_backend.py tests/test_jax_md.py
```

MD 默认读取第一帧，无需能量和力标签。默认固定晶胞、固定磁矩，采用双精度 NVE 积分。有初始动量时会保留，否则按 `--temperature-K` 采样，未指定温度时从静止开始。加 `--ensemble nvt --temperature-K 300 --friction 0.01` 可使用 Langevin 温控，摩擦系数单位为 fs⁻¹。`--spin-rate` 可设置磁矩进动方程 `dM/dt = γ M × F_m` 的有符号系数 γ，单位为 μB/(eV fs)。请根据体系确定系数并检查步长收敛性。详见 [JAX-MD 接口与数值验证](jax-md.md)。

### 自旋温控与变磁矩

以下两个选项对应 [Spin-MLIPs 的 LAMMPS FIX-SIB](https://github.com/luowh35/spin-mlips/tree/a86c14c43062b4d6200e4efdcb10b8fb0891b799/interface/FIX-SIB)。它们和 `--spin-rate` 三选一。

| 选项示例 | LAMMPS 接口 | 磁矩更新 |
| --- | --- | --- |
| `--spin-langevin 300 0.05` | `langevin/spin/sib` | 进动、横向阻尼和随机热浴，保持模长 |
| `--spin-glangevin 300 0.05 235.75` | `glangevin/spin/sib` | 另加纵向漂移和噪声，模长也可变化 |

参数依次为自旋热浴温度（K）、无量纲横向阻尼 `alpha_t` 和纵向迁移率 `gamma_L`（μB²/(eV·ps)，在 LAMMPS 接口中简写为 1/(eV·ps)）。0 K 时保留阻尼，关闭噪声。数值仅作示例。

```sh
python -m step md --model results/jax/best_model.pth --input examples/synthetic/test.extxyz \
  --steps 100 --dt-fs 0.5 --ensemble nvt --temperature-K 300 --seed 7 \
  --spin-glangevin 300 0.05 235.75 --spin-seed 12345 --output results/jax/variable.extxyz
```

- 晶格与自旋可以设不同温度。只演化自旋时，去掉 `--ensemble nvt --temperature-K 300` 并加 `--freeze-lattice`。轨迹中的 `temperature_K` 是晶格动能温度，`spin_bath_temperature_K` 记录自旋热浴设定值。
- 每个原子步前后各推进半步自旋。每个半步的预测和校正共用横向噪声，纵向噪声只加一次。省略 `--spin-seed` 时，程序从 `--seed` 派生独立随机数流。JAX 和 LAMMPS 使用不同随机数生成器，相同种子会产生不同轨迹。
- 请为要演化的磁性原子提供非零初始磁矩。零向量和非磁元素保持原值。变磁矩使用完整的 `−∂E/∂M`，请检查势在目标模长范围内的纵向力，并减小步长检查模长分布是否收敛。自定义积分可用 [`step.jax_smd.SpinSIB`](jax-md.md#sib-spin-thermostats)。

### GPU 与编译缓存

示例配置指定了 CPU。使用支持 CUDA 的 JAX 环境时，给训练、评估或 MD 命令加 `--device cuda`。首次运行会针对输入形状编译。若在同一环境重复运行相同形状的任务，可以在启动程序前设置私有目录来复用编译缓存。

```sh
python -c 'import jax; print(jax.devices("gpu"))'
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/step-jax"
mkdir -p -m 700 "$JAX_COMPILATION_CACHE_DIR"
export JAX_ENABLE_COMPILATION_CACHE=true
```

短任务的编译时间可能超过计算时间。更换模型、精度、批次形状、运行环境或硬件都可能触发重新编译。比较速度时建议同时记录从启动到结束的总时间及预热后的单步耗时。

实测显存时，在启动 Python 前设置 `export XLA_PYTHON_CLIENT_PREALLOCATE=false`，让 JAX 按需申请显存。否则 `nvidia-smi` 中的占用可能主要来自预分配的内存池。

### cuEquivariance 加速

在能使用 GPU 的 JAX 环境中安装对应版本的 CUDA 算子。以下以 CUDA 12 为例，CUDA 13 环境将包名中的 `cu12` 换为 `cu13`。

```sh
python -m pip install -e ".[cueq]" "cuequivariance-ops-jax-cu12==0.14.1"
python -m step evaluate --backend jax --tp-backend cueq --device cuda --verify-torch --model results/jax/best_model.pth --input examples/synthetic/test.extxyz
```

训练和评估加 `--backend jax --tp-backend cueq --device cuda`，MD 加 `--tp-backend cueq --device cuda`。JAX-SMD 可直接调用 `load_potential(path, symbols, displacement, tp_backend="cueq")`，加载一次后重复使用。JAX 默认使用原生张量积。切换至 cuEquivariance 可以沿用已有的 STEP v3 权重。FC 和 UVU 是两种模型结构，各自需要对应的检查点。

[两层、32 通道的配置](../examples/synthetic/jax-2x32.yaml)使用默认的 FC（全连接张量积）。对每条允许的角动量耦合路径，FC 用 32 × 32 个随距离变化的权重混合通道。UVU 在边上用 32 个权重逐通道加权，邻居求和后再混合通道。要训练 UVU，可在训练命令中加 `--edge-tp uvu` 并指定新的输出目录。

以下命令使用合成的 Fe₂ 数据验证流程。正式模拟请替换为经过验证的势。

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m step train --config examples/synthetic/jax-2x32.yaml --device cuda --output-dir results/fe-2x32
python -m step evaluate --backend jax --tp-backend cueq --device cuda --verify-torch --model results/fe-2x32/best_model.pth --input examples/synthetic/test.extxyz
python -m step md --tp-backend cueq --device cuda --model results/fe-2x32/best_model.pth --input examples/synthetic/test.extxyz --steps 100 --dt-fs 0.5 --temperature-K 300 --spin-rate 1.5 --output results/fe-2x32/spin.extxyz
```

### 性能对照

在单张 RTX 4090 上，用相同权重和输入对照 PyTorch 主分支。两层 32 通道的 2000 原子 UVU 模型，双精度训练每次更新从 783.41 ms 降到 51.92 ms，进程显存峰值从 13,678 MiB 降到 3,036 MiB。固定磁矩 NVE 从 274.12 ms/步降到 17.88 ms/步，峰值从 12,476 MiB 降到 2,014 MiB。详见[训练和 MD 同卡实测](jax-md.md#training-and-md-timings-with-cuequivariance)及 [JAX-SMD 单次求值](jax-md.md#jax-smd-timings-with-cuequivariance)。

两层 32 通道、2000 原子的周期 bcc Fe，各跑 4000 步双精度 NVE，步长 0.5 fs。舍去前 40 步后按平均耗时[折算单卡日步数](jax-md.md#projected-daily-throughput-for-2000-fe-atoms)。

| 模型 | 固定磁矩 | 自旋进动（`--spin-rate 1.5`） |
| --- | ---: | ---: |
| UVU | 470.9 万步/天 | 120.7 万步/天 |
| FC（默认） | 125.1 万步/天 | 28.8 万步/天 |

固定磁矩时不更新自旋。开启进动后，每个原子步前后各推进 0.25 fs 自旋。测试使用随机权重，计入邻居表重建和逐步取回状态，未计入首次编译与写盘。真实势、温度和输出频率会影响吞吐量。

同一体系单独测试变磁矩模式 `--spin-glangevin 300 0.05 235.75`，每种模型跑 1000 步，舍去前 40 步后，UVU 约 **182.3 万步/天**，FC 约 **42.7 万步/天**。前 4 步与使用相同噪声和主分支 PyTorch 磁力的独立积分对照，磁矩分量最大绝对差为 3.11×10⁻¹⁵ μB。

## LAMMPS 导出

```sh
python -m step export-lammps --model results/fc/best_model.pth --output results/fc.pt --report results/export.json
```

程序将模型导出为 TorchScript，并在多种图上核对能量和梯度。实际运行需要另外准备兼容的 LAMMPS 接口和 LibTorch 环境。详见[导出说明](export.md)。

## 使用自己的数据

参考[示例配置](../configs/example.yaml)和[训练文档](training.md)。训练和评估需要每个结构的总能量、每个原子的力和三分量磁矩。非磁性位点填写零向量。磁力和晶胞标签可选。没有维里标签时将 `cell_label_kind` 设为 `none`。

YAML 内的路径相对配置文件解析，命令行路径相对当前工作目录解析。示例模型和对应的导出文件仅供流程测试，不能用于实际材料模拟。
