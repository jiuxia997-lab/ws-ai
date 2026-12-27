# R190-A 静态效果语义编码器

独立分支 feat/r190-a-semantic，基准 3867cf51c2f453bb0f15d9d11da19b5ef20c01a9。仅工程验证。沿用 R189 的公开 actions，基础状态、候选、卡号词表和合法性掩码保持独立。没有训练、对局、GPU、搜索或真实分片读取，也没有验证棋力及实际动态授予出现率。

## 验证结果

CH-0.7 CardDB(engine_v2=True) 加载静态卡库，索引仅使用 decks/ch07 下 tuizi、xingta、airen_v2、hyj、mxd、8ytjll、gay、jukufll、tdc、dct。没有读取其余牌表。固定语法无需拟合。统计单位为去重规范卡号或独立 Act 块，包含整卡内嵌程序。长度以压缩前 token 计。

|对象|可编码|无未知标记|最短 / P50 / P90 / P95 / P99 / 最大|超过 96|
|---|---:|---:|---|---:|
|整卡|194/194|181/194 (93.30%)|8 / 51 / 124 / 160 / 187 / 218|26 (13.40%)|
|Act|41/41|41/41|12 / 26 / 38 / 46 / 49 / 49|0|

合成公开 use_act 菜单按 Card.blocks 原始下标匹配 41/41。13 张整卡部分未知，含 12 次无法识别的参数（&lt;argument&gt;）及 2 次缺少关联子块的 GainEffect（&lt;grant&gt;），未识别的顶层命令或触发时点为 0。自由文本参数统一脱敏。无未知标记仅表示语法投影覆盖，不能证明效果执行等价。首轮 170 张无未知标记，集中修复统一布尔值、区分时点分隔与逻辑或、剔除选择提示并处理名称关系。初版证据见 initial/。

11 组 unittest 通过，含开发内合成留卡、同构换名换号、费用和区域、嵌套、部分未知、长程序、动态组批、换序、UID、公开字段隔离、旧输入、索引往返和有限梯度。85/85 项保护资产 SHA256 匹配 r133/before.json。Python 3.11.9，torch 2.15.0+cpu，种子 190。单线程 B=1、N=16，预热一次后 15 次中位数，静态菜单编码 0.281 ms，网络前向 2.986 ms。共享 CPU 下短测，仅供预算参考。138497 参数，96 维 token 和位置嵌入、宽 3 门控卷积、掩码注意力池化、数值投影和归一化。未实测 GPU 或 AMP。

## Token 和索引协议

r190_semantic_v1，解析器 1.1。完整 433 项映射见 r190_dsl.VOCAB 和 semantic_index.json 的 vocab。PAD=0、UNK=1，其余按固定结构词排序。新增静态卡用原 index["vocab"] 构建，未收录词映射 UNK。只缓存静态数据。卡号只作查表键。词表和结构指纹分别覆盖词号映射、字段顺序与尺度及版本和语法集合。语义定义改变须提升解析器版本。

- CARD 或 ABILITY 后跟类别、颜色和触发图标。BLOCK 标签、时点或 COST、BODY、顺序命令与参数、END 构成程序。REQUIRE、LIMIT、ALARM 修饰能力，花括号保留作用域，GRANT 和 RETURN 包围内嵌块。条件、区域、控制符、X 公式、重复和生命周期直接使用结构词。名称与特征等用 REL 代替具体值，不保留名称间的精确对应。整数保留 0–32 及 500 的正倍数至 20000，其他幅度用 LARGE，负号用 NEG。忽略提示和 AIChoice。
- 超长时保留头尾各 16，中间放 TRUNC 和 63 个等距有序样本。若丢失全部 UNK 则首个中段样本改回 UNK。采样可能拆散局部语句，完整摘要先于压缩计算。每行记录 length 和 unknown。
- play_char 等取整卡。use_act 只取匹配的 Act，含有稳定定义下标的自授予。hand_action 的 0 只匹配唯一印刷 HandAction。无法定位返回 UNK + UNRESOLVED，缺卡返回 UNK + MISSING，两者 present 为真。外部授予若没有唯一公开标识，需要生产方提供公开来源定义、能力路径和有效期，不能从 UID 或审计数据推断。无卡及旧版无 actions 输入走零向量。补齐全零，token_mask 真表示有效。候选合法性始终由原模型决定。

## 48 维摘要

下表每行依次列出三维及其分母。按所选子树累计，含条件分支和嵌套，除以分母后截到 [0,1]，第 35、36 维允许 [-1,1]。布尔量取 0 或 1。数值为静态规模提示，默认无参效果量 1，X 不代入未来结果，不按重复次数展开。费用为模式计数或字面数量，动态非库存费用可按一次出现计，备选分支也会累计。

|维度|字段与分母|依序来源|
|---|---|---|
|1–3|level/4 cost/6 power/15000|卡等级、印刷费用、战力|
|4–6|soul/4 traits/4 counter/1|魂、特征数、反击属性或 Act_Backup|
|7–9|combo/1 blocks/6 Auto/4|联动属性、块数、自动块数|
|10–12|Act/3 Cont/3 event/1|启动块数、持续块数、事件类别|
|13–15|grants/3 uses/4 stock/8|GainEffect 或 GainSpecialEffect 次数、每回合限制之和、库存费用|
|16–18|discard_cost/5 rest_cost/4 self_exit/2|弃牌费用、横置费用、SendSelf 次数|
|19–21|other_cost/4 clock_cost/3 marker_cost/4|Send 数、Clock 或 HandClock、指示物支付|
|22–24|joint/3 optional/6 choices/6|非 OR 多项费用组、询问或可支付等、Choose 或 Search 次数|
|25–27|targets/8 opponent/6 draw/6|选择数量上界提示、Opponent 前缀参数数、DrawCard 数量|
|28–30|search/5 recover/5 discard/6|牌库检索次数、休息室检索次数、Discard 数量|
|31–33|mill/12 top/6 damage/8|Mill 与 Brainstorm 数量、窥视重排牌顶相关次数、Burn 数量|
|34–36|heal/4 power_delta/12000 soul_delta/5|Heal 数量、GainPower 合计、GainSoul 减 LoseSoul|
|37–39|special_play/4 move/8 marker/5|Change 等特殊登场次数、移动交换回手次数、含 Marker 操作或参数的行数|
|40–42|restrictions/4 conditions/10 depth/6|禁止类参数数、If 和前置条件数、最大括号及授予深度|
|43–45|repeat/4 dynamic/6 delayed/4|Repeat 或 PerClimax 次数、X 参数数、Schedule 或 Until 次数|
|46–48|windows/6 unknown/1 truncated/1|已识别时点与持续范围数、未知标志、截断标志|

## R190-B 接入

将 trainer/sim 放在 Python 模块路径。实验目录为 D:/temp/ws-d11-native-9bfda18/r190-a，内有 summary.json 和 semantic_index.json。复现时设置 OMP_NUM_THREADS、MKL_NUM_THREADS、OPENBLAS_NUM_THREADS、PYTHONUTF8、PYTHONDONTWRITEBYTECODE 均为 1，隐藏 CUDA 设备，运行 `python tools/r190_semantic_check.py <全新输出目录>`。

```python
import r190_semantics as sem

fixture = sem.make_semantic_fixture()
net = sem.SemanticEncoder(fixture["vocab_size"])
z = net(**fixture["features"])  # [2, 4, 64]
candidate_mask = fixture["candidate_mask"]

idx = sem.load_semantic_index("D:/temp/ws-d11-native-9bfda18/r190-a/semantic_index.json")
assert sem.get_semantic_metadata(idx) == fixture["metadata"]
# xs 为未补齐的公开菜单列表，N 与基础模型组批宽度一致
features = sem.collate_semantics([sem.encode_menu(x, idx) for x in xs], max_candidates=N)
z = net(**features)
```

训练中每次重新前向。只有冻结后才可按权重版本、索引版本和语义行缓存输出。

- vocab_sha256 `724595a4a9648102ed3c5e483658d6142da24589e2a352d6c4bc3d708e44df85`
- feature_sha256 `be5bd6858d25f1f5ff40dee9a37533f172006ae7f7e34ab4fba5e16a1fcbd76b`
- index_sha256 `b34f411f47da628ad68d2534334fabe3fdd078355b47bfd63b66fbb90ad68d7d`
