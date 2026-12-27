# R189-B · RTX 4060 独立训练环境

基线 `4fe50384646261b6a3ba861d9cd91695831505dc`，分支 `feat/r189-b-gpu`，工作树 `D:\Weiss Schwarz CH-0.6\trainer-r189-gpu`。环境和证据在 `D:\temp\ws-d11-native-9bfda18\r189-b`，入口为 summary.json。仅工程验证，正式训练、对局和晋级均为零。未读取 R189-C 或六套留出数据。LiveSearch v4 保持 CPU 六世界合批。

**建议 R190 从 150 万参数、Batch 256、FP32 建立参考，再试 512 和 FP16 AMP。** FP16 在 512 时比 GPU FP32 快约 18%，本批首选和前三顺序均保持。BF16 最快，但有首选变化。暂不需要梯度累积或更大显存。250 万、400 万仅作预算，先测新编码器实际长度和激活开销。

## 环境与隔离

- Windows 11 家庭中文版 10.0.26300，i9-12900HX，16 核 24 线程。初查负载 22%，4 个 Python 进程，系统可见内存 15.73 GiB、可用 5.90 GiB，C/D 可用 10.83/35.27 GiB。
- NVIDIA GeForce RTX 4060 Laptop GPU，WDDM，8188 MiB，初查已用 1447 MiB、利用率 2%。驱动 621.01 报告 CUDA UMD 13.5。未发现 nvcc、CUDA 环境变量或标准 Toolkit 目录。未安装系统 Toolkit，没有修改驱动、系统配置或 CPU 依赖。
- 依照 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 和 [NVIDIA 兼容性表](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)，从 [官方 cu132 索引](https://download.pytorch.org/whl/cu132/torch/) 取 CPython 3.11 Windows amd64 的稳定版 2.15.0+cu132，与原 CPU 版本对齐。分段下载后核对完整 SHA256 为 `6a8508e286b91dfd4cd47a1063f62d8d303e7178426ffbff79f074ca822fd926`。原单连接 pip 下载取消，仅涉及本次安装。
- Python 3.11.9，NumPy 2.4.6，Wheel CUDA 13.2，cuDNN 92600，pip check 通过。其他固定版本见 tools/r189-requirements.txt，torch 独立固定在初始化脚本。原 Python 前后 pip freeze --all 的 SHA256 均为 `1ec9c16fb34dc503764aa0dc8b19e3d865644d0d8abeb68c31e14e841d8c4500`，复查 2.15.0+cpu、CUDA False。
- GPU CUDA True，原生 BF16 True。健康检查覆盖显卡张量、双向传输、同种子随机张量复现、矩阵前向、反向、裁剪、AdamW 更新，额外 4 MiB 申请和释放后 allocated 从 9216 回到 9216 字节。未声称完整训练确定性。85/85 项与 r133/before.json 的 SHA256 一致。

## 输入和兼容性

按 tools/r174_audit_livesearch_v4.py 的 CHAMP_CKPT 只读导入 `r171/decoupled_heads/r171c_v3_H_yn_all3.pt`，SHA256 `c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86`。ArenaNetV3 共 720171 参数。真实输入来自 R175 sample 1759210000–1759210009，有效菜单按种子 189 打乱取 1024，状态 128 维、候选 120 维、长度 2–51，含 Main 417、Attack Choice 267、Attack Mode 168、Clock 116、Climax 56。另用合成 Yes/No 和其他选择测试非连续张量、Actor 单独推理与掩码，未混入吞吐。测试 3/3 通过。

首轮原版 AMP 在 arena.py:873 因 FP32 目标与 Half/BFloat16 写入类型不同失败，见根目录 test.log 和 cuda.log。一次集中修复在独立 prepare 接口为新副本注册 forward hook，适配器返回值对齐残差输入，类别输出恢复 FP32。原始 Arena、注意力和分组路由未改。修复结果见 fixed/。局部解冻更新仅改变 16 个适配器张量。原权重 GPU 副本导出为 CPU 张量，用原 CPU 解释器重新加载，元数据、权重、同批输出和梯度逐项相等。仅验证权重交换，不含优化器续训。临时文件禁止晋级。

同一冻结模型、前 256 个菜单，以 CPU FP32 为参照。数对为最大/平均绝对误差。logits 指适配后的原始候选分数，概率为分层合成后的动作概率。反向用相同参数和工程损失，比较裁剪前、撤销缩放后的梯度。

|CUDA|logits|概率|Critic|梯度|Top-1 相同|前三顺序变化|
|---|---|---|---|---|---:|---:|
|FP32|1.34e-5/1.46e-6|1.07e-6/5.32e-9|4.17e-7/8.01e-8|5.96e-7/4.46e-9|256/256|0|
|FP16|0.0185/0.00222|0.00296/1.01e-5|0.000836/0.000175|0.000391/3.77e-6|256/256|0|
|BF16|0.134/0.0187|0.0282/7.69e-5|0.00745/0.00122|0.00238/2.48e-5|255/256|2|

13 条 CPU 前两名概率差 ≤0.001 的菜单均未换首选。BF16 在零基行 241 换首选，CPU 前两项约 0.4909、0.4706。有效动作、类内及类别掩码一致，非法位置为预期负无穷，合法位置及梯度无非有限值。三种精度类别/类内/动作概率和最大偏差均 ≤8.35e-7。跨设备未达到位级等价。

## 短时性能

原 CPU 单线程，进程内组批、0 worker。每格独立临时副本，前 2 次预热，后 5 次同步计时。重复同一前缀批，AdamW 1e-5，裁剪 1，FP16 GradScaler 初值 128。人工负载为合法动作均匀交叉熵加 Critic 输出平方，未用教师标签。含首轮、局部更新和健康检查累计 186 次优化器更新。时间从已转张量的菜单组批到更新完成，包含每段 CUDA 同步，排除磁盘、一次性编码、评估、落盘和采样。短时观测受并行任务及时钟波动影响。

表内为条/秒，括号内为同 Batch 对 CPU 倍数和峰值 allocated MiB。

|Batch/宽度|CPU|FP32|FP16|BF16|
|---|---:|---:|---:|---:|
|32/35|803|1121 (1.40×,35)|1084 (1.35×,32)|1247 (1.55×,32)|
|64/35|1048|2295 (2.19×,54)|2174 (2.08×,47)|2384 (2.28×,47)|
|128/37|1007|4023 (3.99×,95)|3775 (3.75×,89)|4344 (4.31×,89)|
|256/48|774|7335 (9.48×,221)|6756 (8.73×,194)|8226 (10.63×,194)|
|512/48|767|9918 (12.93×,435)|11702 (15.26×,375)|12142 (15.83×,375)|

512 的组批、传输、前向含损失、反向、裁剪和更新均值如下，单位 ms。全档原始计时在 summary.json 的 raw_ms。显存为 PyTorch 分配器统计，未包含桌面和 CUDA 上下文。

|模式|组批|传输|前向|反向|更新|峰值 reserved MiB|
|---|---:|---:|---:|---:|---:|---:|
|CPU|9.0|0.1|291.2|361.7|5.4|—|
|FP32|10.32|1.42|19.50|17.66|2.73|482|
|FP16|7.86|1.37|17.30|14.73|2.49|504|
|BF16|7.63|1.31|17.36|13.80|2.07|504|

原 CPU 把 1024 条列表转为张量约 146 ms，逐轮重复转换可能比 GPU 计算更慢。建议分片预编码、按长度组批，低内存时限制预取。GPU 端 canonical_menu 的 unique、宽度转整数、适配器循环和 sel.any() 可能同步，未单独归因。采样可用少量 CPU 进程和有界队列，优先给现有对局留资源，监测 RAM 后再加 1–2 个加载进程。未实测采样与训练持续并发。

## 规划估算

取 FP32 Batch 512 的 9918 条/秒，耗时按参数比线性放大。下表为 1/10/20 轮秒数。不同精度全表见 summary.json 的 linear_projection。假定已缓存张量、相近菜单宽度和结构。新语义序列长度、注意力、尾批及 I/O 可显著改变结果。

|样本|72 万|150 万|250 万|400 万|
|---|---|---|---|---|
|3 万|3/30/61|6/63/126|11/105/210|17/168/336|
|5 万|5/50/101|11/105/210|18/175/350|28/280/560|
|10 万|10/101/202|21/210/420|35/350/700|56/560/1120|
|30 万|30/302/605|63/630/1260|105/1050/2100|168/1680/3360|
|50 万|50/504/1008|105/1050/2100|175/1750/3500|280/2800/5600|
|100 万|101/1008/2017|210/2100/4200|350/3500/7000|560/5600/11201|

按同一比例粗估 FP32 峰值 435/906/1510/2416 MiB，相对初查空闲 6692 MiB 的名义余量为 6257/5786/5182/4276 MiB。仅首档实测，线性假设不构成显存上限。建议额外留出至少 2 GiB，长序列先降 Batch 再考虑累积。

## 复用

在独立工作树执行。已有 venv 只检查，新建可传入其他空路径和已验证 Wheel。复现时使用新输出目录。原 CPU 参考用 python，GPU 用独立解释器。

```powershell
Set-Location 'D:\Weiss Schwarz CH-0.6\trainer-r189-gpu'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$root='D:\temp\ws-d11-native-9bfda18\r189-b'
$gpu="$root\venv-gpu\Scripts\python.exe"
& .\tools\Initialize-R189Gpu.ps1
& $gpu tools/test_r189_gpu.py
$out=Join-Path $root (Get-Date -Format 'yyyyMMdd-HHmmss')
New-Item -ItemType Directory $out
python tools/r189_gpu.py cpu $out
& $gpu tools/r189_gpu.py cuda $out
python tools/r189_gpu.py finish $out
```

本次 CPU 参考在根目录生成，修复后复用相同 cpu.json、ref.pt 在 fixed 子目录运行 cuda 与 finish，汇总至根目录。后续使用 r189_device.Runtime、load、amp、scaler 和 export_cpu，模型必须来自相同架构模板。未执行完整引擎回归或正式棋力门禁。
