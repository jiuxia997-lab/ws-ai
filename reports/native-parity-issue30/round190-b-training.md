# R190-B · 通用策略研究训练框架

基线 `3867cf51c2f453bb0f15d9d11da19b5ef20c01a9`，分支 `feat/r190-b-training`，工作树 `D:\Weiss Schwarz CH-0.6\trainer-r190-training`。只从 6f1c2b1 复用原样的 tools/r189_device.py。证据目录 `D:\temp\ws-d11-native-9bfda18\r190-b`，根目录 summary.json 含提交、参数名、漂移、梯度、逐项指标及计时。工程检查完成，正式训练、G1/G2、选模与晋级均未启动。未访问在产数据、旧监督及语义工作树。原 CPU/GPU 环境无依赖变更，保护清单 85/85。

## 研究模型和训练范围

父模型为 r171/decoupled_heads/r171c_v3_H_yn_all3.pt，SHA256 `c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86`。r190_policy_v1 复制冻结父网络，保留 128/120 输入与 192 隐藏宽度。按原 canonical_menu 的逆映射对齐语义，用门控残差接入候选交互前，复用 Arena 分层概率和独立价值头。只清零残差末层，present=False 强制残差为零。目标仅 main_action 时实测如下。

|配置|新增可训练范围|总参数|可训练|
|---|---|---:|---:|
|A0|指定组适配器|720171|24832|
|A1|A0 加 action_bias、fuse|720171|111553|
|A2|A1 加 query、key、value、menu_norm、pool_score|720171|223297|
|B|A2 加语义和融合|845867|348993|
|C|B 加 30% 身份丢弃|845867|348993|

B/C 仅使用测试文件内的 Mock。真实总量为 835499 加真实编码器参数量（融合层 115328）。真实模块未接入，未扩宽主干。冻结 Critic、状态和候选编码器、卡号嵌入及门控、类别头和非目标适配器。默认仅在训练时按菜单内相同非零 ID 共享丢弃，零 ID 保留，不改变基础特征、语义和合法菜单。计时批观测 452/1536 个有效位置丢弃（29.43%）。父模型单独 FP32 前向。

损失使用同根六世界差值及其标准误，平局阈值 1e-7，高不确定为绝对差小于两倍标准误，其他不足 0.015 为弱优势。稳定有序对用 softplus 排序，软目标只在已搜子集重归一化。两项仅用于目标组。全菜单父到学生 KL 和可靠一致样本负对数似然覆盖所有组，replay/advantage 调整样本权重。可选 aux 为类别和类内 KL 之和，默认 0。可按块给 rates，支持 AdamW、StepLR、累积、裁剪、AMP 跳步记录。非目标策略仍会受共享层影响，必须单独查看保持率与概率漂移。

## 数据和评估边界

正式入口限定 R189-C2-v1、schema 2、当前规则及父模型，拒绝隔离或未放行的部分生产清单。核验 frozen/dictionary.json 后按牌号建立静态表，模型 ID 用父词表映射，未知为零。各 split 经 training_cert.load 逐分片认证，训练顺序按种子及 epoch 在 512 条缓冲内打乱，0 worker。仅 x 进入输入转换与语义编码，标签、牌组和配对种子只参与损失或统计。搜索覆盖与合法掩码独立。正式循环只用 train 更新、dev 记录，diagnostic 可经 stream 与 evaluate 单独调用。未模拟认证通过，仅验证错误清单拒绝和合成样本格式。

按组报告稳定优势排序准确率作为 G1 可分性指标，另报一致保持、实际首选保持、全组高置信吸收、净收益、每千条和每次修改收益、类别转移、动作/类别/类内总变差、第三动作、掩码、分牌组及去首一/二套结果。未搜索的新首选不填零价值，另报覆盖率。按配对 seed 做 500 次 bootstrap。G2 只接收独立验收和外部完整安全审计，按 AGENTS.md 执行，正收益要求旧池 6/8、新池 8/10，去最高两套仍须正收益，高置信吸收无硬阈值。四条手算 fixture 净增 1、每千条 +250、每次修改 +0.5、第三动作 25%、吸收 1/3。均为指标单测，不能据此放行。

## 有限核验

合成菜单 3–7 项，另测单候选、无监督、极小概率、未搜索扰动和负无穷填充。首轮 gpu.log 的测试断言忽略补齐宽度，0 更新。集中修正按合法位比较并核对填充。verified/gpu.log 运行 12 次更新后，恢复断言受负例重设全局 RNG 干扰，调整测试顺序让连续路径紧接保存。complete 运行 24 次更新，全轮 36/500。所有权重仅工程用，禁止正式复用。

五档评估模式初始输出与父模型逐项一致。两次更新后冻结参数和价值输出保持，合成非目标首选保持 100%。B/C 编码器梯度范数由首步 0 变为次步 0.005782，实测有参数漂移。FP32 恢复下一步最大参数差 6.71e-8，GPU 保存后原 CPU 2.15.0+cpu 推理最大动作概率差 5.96e-7。错误架构、输入格式、卡号及语义词表拒绝。恢复限同运行配置、优化器步边界，正式入口按完整 epoch 保存。工程标记参与校验，禁止用工程权重正式续训。

RTX 4060 Laptop，torch 2.15.0+cu132，C 档 Batch 256，1 次预热加 3 次计时。含同步传输、父和学生前向、损失、反向和更新，已在内存组批，排除数据解析、评估与存盘。峰值为 PyTorch allocated。无溢出跳步，未注入溢出故障。

|精度|条/秒|峰值 MiB|
|---|---:|---:|
|FP32|4805|58.80|
|FP16|4460|85.18|
|BF16|4003|85.18|

保持 CUDA FP32 默认。小型 Mock 的短测不能外推正式 DSL 成本，未验证 LiveSearch v4 或真人服务部署。

## 调用

```powershell
Set-Location 'D:\Weiss Schwarz CH-0.6\trainer-r190-training'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$gpu='D:\temp\ws-d11-native-9bfda18\r189-b\venv-gpu\Scripts\python.exe'
& $gpu tools/r190_train.py
# 如需独立复现实验，先创建新的空目录 $out
& $gpu tools/test_r190_training.py gpu $out
python tools/test_r190_training.py cpu $out
```

将来三线集成并另获授权后，冻结配置 JSON 至少含 seed、mode、targets、lr、epochs。例 A2 结构如下，数值仅示范接口。

```json
{"seed":190,"mode":"A2","targets":["main_action"],"lr":0.0001,"epochs":1,"batch":256,"accumulate":1,"device":"cuda","precision":"fp32","rates":{"base.fuse":0.00005},"objective":{"weights":{"rank":1,"soft":1,"kl":1,"keep":1,"aux":0}}}
```

B/C 必须接入真实 trainer/sim/r190_semantics.py，将 get_semantic_metadata 的完整 JSON 固定到配置 semantic 字段，核对 r190_semantic_v1、vocab_size、vocab_sha256、feature_sha256、parser_version、48/96/64 和公开 x 的对齐。缺模块报错，不回落到测试实现。可传 --index 读取已固定索引，省略时按静态表构建。以下命令仅供后续正式授权，传入事前固定的哈希和全新输出路径。

```powershell
& $gpu tools/r190_train.py formal --dataset $certifiedRoot --manifest-sha $manifestSha --config $frozenConfig --config-sha $configSha --output $newOutput
```

真实语义、正式认证数据正例、长时训练与独立验收均待汇合验证。
