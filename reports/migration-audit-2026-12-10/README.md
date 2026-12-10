# 目录统一后的复查与修正

复查基于已合并的 PR #18（`0153446`），开发目录为 `D:\Weiss Schwarz CH-0.6\trainer`，原 `EmiliaSelfPlay` 路径继续作为指向同一目录的 Junction。

## 已修正

- 本地 main 多出 `42fdc18` 自动存档提交，只包含一个 `.pstats` 文件，导致与 origin/main 分叉。将原本地分支完整保留为 `archive/local-main-autosave-20261210`，重新从 origin/main 建立 main。没有改写提交，没有推送 main。新工作分支为 `feat/migration-risk-check`。
- 用户明确选择关闭定时自动提交。已禁用并停止本机 `WS-AI autosave`，实际任务状态为 `Disabled`。旧脚本仍保留在仓库外，不再执行。已保存的工作区文件不会因额度用尽而删除；完成任务后由 AI 正式提交、推送，用户在网页处理 PR。
- `trainer/sim/selfplay.py` 原来从工作目录读取旧 CH-0.6 资源。现在支持 `--game-root`、`--games`、`--seed` 和两副牌名称，默认读取本机 CH-0.7；无资源或参数不合法时明确报错，卡牌守恒失败时返回非零退出码。引擎测试的默认资源路径同步修正。
- 当前 `trainer/python/bridge_server.py` 仅有桥接与特征两个文件，模型、启发式、奖励和 RL 模块缺失。现在先检查模式依赖，缺失时明确拒绝启动，再创建输出文件；不会悄悄加载历史目录模块。这项修正暴露了原生模型适配的实际缺口，没有补齐该功能。
- 桥接默认输出改为相对于源码的 `trainer/data/` 和 `trainer/models/`，支持显式 `--game-root`、`--card-data`，不再依赖当前工作目录推导游戏资源。
- `Run-CH07Campaign.ps1` 的训练前验证补上通用次数限制等恢复修复测试与本轮启动测试，并将显式游戏路径传给依赖游戏资源的测试。
- `.gitignore` 补上 `.tools/`、`train_client*/`、游戏资源目录和 exe 的排除规则。自检增加本地 main 同步、定时任务状态、禁止入库文件和 50 MB 上限检查，并在有警告时返回非零。
- `.gitattributes` 对实验 `source/` 快照保留逐字节内容，避免另一台电脑的 Git 行尾转换使冻结源码哈希失效；历史快照的行尾和空白按原样保留。
- 自检同时检查冻结源码本身及当前源码与基线是否一致。修正 Windows PowerShell 5.1 读取无 BOM 的 UTF-8 脚本时，中文匹配字面量被误读造成的假警告；文档标记比较使用 ASCII。
- 更新 AGENTS、README、DEV_DOC 和 MIGRATION，明确历史命令的工作目录、当前入口、定时任务关闭状态及原生桥接能力边界。

## 验证

使用 `C:\Users\九夏\AppData\Local\Programs\Python\Python311\python.exe`（3.11.9，torch 2.15.0+cpu）。工具隔离环境另有 Python 3.13，未安装 torch/numpy；正式结果均由项目的 Python 3.11 运行。

- 引擎测试：67 通过，0 跳过。
- 等级选择：5 通过。
- Arena：4 通过。
- 恢复修复：7 通过。
- 启动：5 通过。覆盖缺少模块时不落盘、真实 TCP collect/echo 请求响应、从其他工作目录启动时的默认输出位置、无效游戏路径和空运行参数。
- 合计 88 项。另从 `D:\temp\ws-migration-audit-20261210` 使用默认游戏路径运行 2 局自对弈，守恒失败数 0。
- `Run-CH07Campaign.ps1` 通过 PowerShell 语法解析；没有启动长期训练。

测试完整输出保存在本机 `D:\temp\ws-migration-audit-20261210`；当前回归清单另见本目录 `validation.json`。

本轮未修改卡牌规则或模型权重。`selfplay.py` 属于引擎源码指纹范围，因此新源码指纹变为 `a9bcd4316ac9c80516bdeaa0725cc5e7fb829b3bdfc207d6d1864e402dca17e4`。不改写既有检查点元数据，旧检查点需用 `--init` 新建训练输出，不能跳过 `--resume` 的版本限制。

`baseline/manifest.json` 冻结本轮源码及三份输入权重的 SHA256，并记录一轮小样本运行检查：每个有序牌组组合使用 4 个种子、交换先后手，共 264 局，对手为 Python 启发式策略。三份权重与旧恢复基线的哈希完全一致，卡牌效果签名完全一致，超时数均为 0，规则缺口记录均为空。样本规模不同，不能将此次胜率与旧 4224 局基线直接比较或解释为模型提升。

## 仍未完成的验收

- 当前主项目桥接尚无与 Arena 权重兼容的原生决策适配器；模型和 RL 模式的缺失模块不能用历史 BC 模块代替。
- `reports/ch07-native-replay-smoke.json` 仍是 5 局、885 个原生决策、匹配前缀合计 123、完整回放 0。用户要求的至少 10 局、首差详情和平均首差序号尚未达成。
- 264 局运行检查和规则测试不能证明引擎与原生游戏完全一致，也没有提供对真实 V6 的胜率。

本轮修正针对目录迁移、入口及提交流程。后续仍需用真实日志逐一定位规则分歧，再完成原生模型接入和对 V6 评测。
