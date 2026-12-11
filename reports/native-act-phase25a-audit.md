# Issue #29 阶段 2.5A · 训练数据审计验证

日期 2026-12-11。接续 `ed479f716ec3374f3b1beff27c8102b35a5baaaf`，分支 `feat/native-act-mapping`。实现断点 [`513d5a0`](https://github.com/jiuxia997-lab/ws-ai/commit/513d5a06a940c3a7fd607542426dee006158fb98)。依据 [Issue #29](https://github.com/jiuxia997-lab/ws-ai/issues/29) 和[独立审查](https://github.com/jiuxia997-lab/ws-ai/issues/29#issuecomment-7604864247)。

## 审计边界

- 以 `(session, episode, decision)` 连接原始请求、预测、回退和执行。检测重复、孤立、缺失、冲突和错序记录。Audit 按局隔离，无法归属的异常隔离本次输入。Shadow CLI 核对运行边界与回执关联，再对预测重算推理、顺序并检查隐私字段不变性。
- 原始帧在纳入证据前通过协议、契约、地图哈希、候选和公共观测字段校验。预测的 state、candidates、mask 与原始帧投影比对，训练样本的输入由该投影重建。输出使用允许字段，探针原始事件、任意附加字段与计时不进入 transition。
- 审计可用 `--checkpoint` 校验权重哈希并重算分数。未提供权重时仅核对分数格式及选中索引，不输出未重算分数。应使用有 checkpoint 的审计做训练证据复核。
- 分开记录未发出决策请求的教师回退、强制执行、模型执行、执行前拒绝与异常执行。当前 ACT 枚举诊断允许 Shadow 验证推理，Audit 仍隔离无原生执行回执的整局。双方退出码用于不同的验收门槛。
- 默认严格。仅使用 `--legacy-v1` 可接收原始协议 v1 且同时缺失两个预测版本字段的历史日志。原始帧和各张量仍需同等校验。部分缺失、错误声明或 v2 缺字段均拒绝。新检查失败时 CLI 保留诊断报告并返回 1。

## 测试与实测

| 任务 | 结果 |
|---|---|
| 聚焦 native_arena 测试 | 18 通过，0 失败 |
| 完整 Python unittest | 78 通过，0 失败，0 跳过 |
| 既有 CH-0.7 规则回归 | 67 通过，0 跳过。该套件仍使用其已有 legacy 配置，本阶段未改变正式 ACT 候选 |
| #28 历史正常局，严格模式 | Audit 与 Shadow 均退出 1，各识别 44 条旧版本字段缺失，0 transitions |
| #28 同一历史局，`--legacy-v1` | Audit 与 Shadow 均退出 0，44/44 帧通过，36 transitions，44 条历史元数据兼容 |
| 本机已有 #29 默认局 | Audit 与 Shadow 均退出 0，158/158 帧通过，135 transitions |
| 本机已有 #29 v2 诊断局 | Shadow 158/158 帧通过。Audit 退出 1，6 次模型选 ACT 后交教师均无回执，整局隔离，0 transitions |
| 本次新跑默认原生局 | NullGfxDevice，P1 模型 bd2 对 P2 V6 tuizi，1/1 正常终局，0 截断，约 23.84 秒。模型 38、强制 12、教师回退 29。Audit 与 Shadow 均退出 0，六类决策均出现，50/50 请求和回执一致，38 transitions |

本机 Python 3.12 系列、PyTorch 2.15.0+cpu、NumPy 2.4.6。复用上次隔离目录和独立编译的匹配插件。程序集 SHA256 为 `ad39bf8ea8c4c05fae8708b22f35247b1c741e77076945f9fa0db7a1276f6bd7`，插件 SHA256 为 `2adf21dc287c7e6031cd0bb4f083c67896c0ab6e570bbb46a32719e53f7e95e3`，协议夹具 SHA256 为 `5a21f5b91dd51a87a9e983ef2be179e5666b54b4350cb7bb859878867d1cdb74`。新局服务 stderr 记录 Windows socket 重置 `WinError 10054`。该局记录仍齐全，异常时点的原因未确认。原始轨迹、审计产物、stderr 和权重仅在本机留存。

回归反例覆盖错误原始 v2 地图、错误契约与候选、预测张量篡改、非有限分数、重复和孤立预测、缺失及错序回执、错座位、v1 严格/兼容边界、意外回退、诊断 ACT 隔离和 CLI 失败码。

## 复现入口

以下命令从仓库根运行。用已经配置项目依赖的 Python，并在进程内将 `trainer/sim` 加入 `PYTHONPATH`。完整单测如遇原机路径，可在进程内将 `test_recovery`、`test_deep_risks`、`test_act_map` 的 `GAME_ROOT` 指向已核验的本机隔离客户端。原生参数沿用 [#28 探针说明](native-probe-portability-issue28.md)，本轮默认探针用 `-Seat 1 -Games 1 -Deck1 bd2 -Deck2 tuizi -TimeoutSeconds 75`，保持 ActProbe 和 ActEnumerate 关闭。

```powershell
python -B -X utf8 -m unittest discover -s trainer/sim -p test_native_arena.py
python -B -X utf8 -c "import sys,unittest,test_recovery,test_deep_risks,test_act_map;from pathlib import Path;test_recovery.GAME_ROOT=test_deep_risks.GAME_ROOT=test_act_map.GAME_ROOT=Path(sys.argv[1]);sys.exit(not unittest.TextTestRunner().run(unittest.defaultTestLoader.discover('trainer/sim',pattern='test_*.py')).wasSuccessful())" $Client
python -B -X utf8 trainer/sim/test_engine.py --game-root $Client
python -B -X utf8 trainer/sim/native_arena.py audit --trace $Trace --predictions $Predictions --checkpoint $Checkpoint --output $AuditOutput
python -B -X utf8 trainer/sim/native_arena.py shadow --trace $Trace --predictions $Predictions --checkpoint $Checkpoint --output $ShadowOutput
```

校验 #28 旧日志时向最后两条命令加 `--legacy-v1`，输出必须指向新文件。

## 遗留与交接

- 上一负责人运行 15 的原始日志未共享，不能复算历史 5 次回退和 7 条缺回执的差异。本机诊断批次是独立证据。
- ACT 正式候选退化、授予撤销证据、完整原生 ACT 执行和结算仍属后续范围。此次没有更改动作编码 v2、权重 v3、ArenaNet 或 ACT 执行入口。
- 当前待独立验收。未启动阶段 2.5B、阶段 3、Issue #30 或训练。主线未合并，Issue #29 保持开放。

## 独立审查后的 2.5A 收尾

从 `fab6a0804daa1280e32be3e09c6887cd2a3c8ee1` 接续。本节更新上文训练样本的导出条件。

- `verified` 和 `verified_mixed` 表示结构、候选投影和回执通过。无 checkpoint 时 `policy_recomputed=false`、无 `checkpoint_sha256`、所有对局 `training_eligible=false`、`transitions=[]`。执行规模仍可通过 `structural_model_actions` 读取。
- 提供 checkpoint 后，先核对哈希并逐帧重算 logits。只有未隔离且含模型执行的对局才标为 `training_eligible=true` 并导出样本。Shadow 验证与筛选汇总均不产生准入凭证。仓库内的下游消费者 `native_curve.py` 只用结构审计计数计算筛选分母，并标明 `audit_scope=structure_only`。旧审计产物需以当前审核器和原 checkpoint 重算。
- 同一 session 和 episode 的决策请求编号必须递增。回执和回退仍按身份关联，允许内层先回执。新增完整请求与回执成组乱序、合法嵌套、预测分数等幅改写和筛选分母的回归。

| 本机保留证据 | 结构通过 / 模型动作 | 提供原 checkpoint 后准入 |
| --- | --- | --- |
| #28 历史 v1，显式兼容 | 44 帧 / 36 动作 | 1 局、36 样本 |
| #28 历史 v1，严格 | 隔离，44 条缺旧预测版本字段 | 0 样本 |
| #29 2.5A 默认原生局 | 50 帧 / 38 动作 | 1 局、38 样本 |
| #29 v2 枚举诊断局 | 158 帧，6 次模型 ACT 选择交教师，整局隔离 | 0 样本 |

上表全部证据的无 checkpoint 审计均导出 0 样本。Shadow 在兼容历史局、默认局与诊断局无失败，严格历史模式拒绝 44 帧。复用了本机原始记录与上文夹具，没有启动新原生对局。按上文命令执行聚焦 unittest 21/21 和完整发现套件 81/81，均无失败或跳过。原负责人运行 15 原始记录仍缺失。
