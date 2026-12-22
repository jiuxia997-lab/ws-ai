# R120　CH-0.7 同权重预检

**严格加载失败，按预案暂停。** 基线 79a9dc9fe9bee1ab78f94a141b146b50a32e471a。仅在 CPU 禁用梯度后调用真实加载入口，未启动客户端，冒烟 0/2、抽检 0/32，未占用种子。没有原生胜率、置信区间、决策占比或败局可供归因。Gate E HOLD，#30 开放，保留 R112 保护版 A2 与原始 Critic。

## 输入与实测首差

- [脱敏索引及完整错误](round120-index.json)。R113 guarded.pt 即 R119 init，SHA256 为 cc75b2c3bb790f13db5039518be48cb75371855205a084720a77dfe71cbef525。备份 46、R119 计划 21、R118 输入 19、核心保护集 9，按路径去重 62 份，加载前后全部匹配。
- CH-0.7 源客户端和隔离宿主的 EXE、UnityPlayer 及 Assembly-CSharp 均一致，程序集符合 Run-NativeArenaProbe.ps1:88。隔离插件匹配 R22 构建和 R41 实跑指纹 9c2050ff…，源安装插件 05c9e2dd… 与本地 Release bc9f3b99… 均不同。未替换插件，未认定不同 DLL 行为等价。
- 受限包内 python -B probe.py 调用 arena.load_checkpoint 与 build_model_from_checkpoint，18 个状态项逐项相等，card_lookup 79 项。native_active.py:229 调用 native_arena.load_policy，同一文件通过检查点读取，在 native_arena.py:182–183 仅按词表构造默认网络后严格加载失败。首次失败发生在推理桥，尚未进入对局决策。
- state_encoder.0.weight 存档 96×122，默认 96×120。action_encoder.0.weight 存档 96×114，默认 96×113。另有 7 个未识别键，涉及独立 Critic、类别头、learned_v1、placement_pin 和 direct_clock_pin。协议 v1、动作编码 v2 匹配不足以证明策略一致。

## 最小兼容范围（尚未实施）

1. 复用 arena.py:1011 的检查点工厂，严格校验 schema v2、hierarchical_v1、独立 Critic、R70 learned_v1、placement_mode=1、direct_clock_version=1 与词表。禁止丢键或补零。
2. native_arena.py:166–172 投影默认使用 schema v1。按 arena.py:341–375 核实并传递本回合主阶段动作数、舞台移动数及候选 reverse 标志。缺可靠来源即拒绝。按实际插件指纹冻结，先检查已有字段，再决定是否补采集。
3. native_arena.py:25–32 仅列六类，未覆盖模型 yesno 与受支持的 choose 单选。核对其语义、合法菜单、费用与检索上下文，保留教师多选及 slot_place 等既有权限。infer:194–205 调用 forward 的动作分数，需要对齐 policy_distribution 的层级概率、Mask 和三项保护。以上为源码差异，尚无运行时失分证据。
4. 固定同窗口比对双方可见输入、候选顺序、概率和保护结果，覆盖普通、直接致命及末牌边界。通过后再冻结新种子，先 2 局冒烟再 32 局，不以教师替代缺失模型决策。

## 决策

[R119](round119.md) Python 对冻结 P 交叉对阵 A2 为 776/1536，tuizi 293/768，xingta 483/768。对手和环境均不同，不能估算 V6 胜率。当前可确认的是原生接入阻塞，不能据此判定策略弱、教师接管或规则差异造成多少失分。建议 R121 优先恢复同权重实测能力，暂缓 v2 大批训练。本轮无参数更新、无模型晋升，资料仅本地保存。
