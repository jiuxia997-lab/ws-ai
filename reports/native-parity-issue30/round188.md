# R188 · 12 套开发牌组与 Python 启动能力

**部分完成，整批训练 HOLD。** 分支 feat/r188-general-ability-coverage，基线 0b0c1c11caeabbef1795e967a66fccd5cd6ffb7d。48 局完赛，46 局工程有效，22/24 对双局有效。两局出现搜索失败，未补赛。修复后没有新的整局验收。保持 H_yn_all3 + LiveSearch v4、SP5、G1/G2、八套历史计划、真人客户端及六套留出不变。无训练、无正式赛或泛化赛。

## 导入

D:/Desktop/cards 只读。新增各 50 张，同号均不超四，按原顺序核对 75 种编号、名称、类别、等级、费用及程序，均直接命中 CardDB.cards。dct 与其余 11 套零卡号重叠。旧 gay 有 8 张 CPK/WE53-69，未改构筑，例外资格未认证。未做全禁限表核查。

|牌组|种数|角色/事件/高潮|原件 SHA256|仓库副本 SHA256|
|---|---:|---|---|---|
|jukufll|21|32/10/8|14452e73596a65cf4de6337b9694940b3253c6639dc6d63ae67a9efa120278b5|同原件|
|wuyue|16|42/0/8|c9bb6cc5447fcdb11519dac09170cac180a0504208db4adcd6bbc547017f31a4|0d0c12c5a9775a45e7f57f01f4e16cc4c9911a280e6050c74e4bdd871a64d368|
|tdc|21|42/0/8|bc0031fad672dc1f084d77470f57bbc2060af0cba2529cf92e523bda0ba9f9f9|同原件|
|dct|17|38/4/8|5e4c24b1bea1dc4a6400376736e44d7cb3bbf1c67cd63ab61c3464c9ac115ff9|同原件|

wuyue 仅转换以下 13 种 44 张。原号链接到日文官方卡表，逐张对照 CH-0.7 英文名、数值、类型、对应效果或触发图标。5HY/W101-P08、5HY/WE43-13、5HY/WE43-34 保持不变。W83-E054 有助太刀 2000，附加自动能力缺少程序。

|原号|客户端号|张|日文卡名|客户端卡名|
|---|---|---:|---|---|
|[5HY/W101-055](https://ws-tcg.com/cardlist/?cardno=5HY/W101-055)|5HY/W101-E055|3|ありがとうの花 中野 五月|Flowers of Gratitude, Itsuki Nakano|
|[5HY/W83-065](https://ws-tcg.com/cardlist/?cardno=5HY/W83-065)|5HY/W83-E065|3|五等分の花嫁 中野 五月|The Quintessential Quintuplets, Itsuki Nakano|
|[5HY/W90-054](https://ws-tcg.com/cardlist/?cardno=5HY/W90-054)|5HY/W90-E054|3|純白の願い 中野 五月|Pure Wish, Itsuki Nakano|
|[5HY/W101-028](https://ws-tcg.com/cardlist/?cardno=5HY/W101-028)|5HY/W101-E028|4|五等分の軌跡 中野 五月|Quintuplicate Trails, Itsuki Nakano|
|[5HY/W101-057](https://ws-tcg.com/cardlist/?cardno=5HY/W101-057)|5HY/W101-E057|4|理想を追い続けて 中野 五月|Continuous Pursuit of Ideals, Itsuki Nakano|
|[5HY/W101-061](https://ws-tcg.com/cardlist/?cardno=5HY/W101-061)|5HY/W101-E061|2|食欲旺盛？ 中野 五月|Hearty Appetite? Itsuki Nakano|
|[5HY/W90-050](https://ws-tcg.com/cardlist/?cardno=5HY/W90-050)|5HY/W90-E050|4|芽生えた信頼 中野 五月|Budding Trust, Itsuki Nakano|
|[5HY/W83-054](https://ws-tcg.com/cardlist/?cardno=5HY/W83-054)|5HY/W83-E054|2|外車で登校 中野 五月|Chauffeured to School, Itsuki Nakano|
|[5HY/W101-053](https://ws-tcg.com/cardlist/?cardno=5HY/W101-053)|5HY/W101-E053|4|気づけた想い 中野 五月|Realized Feelings, Itsuki Nakano|
|[5HY/W101-059](https://ws-tcg.com/cardlist/?cardno=5HY/W101-059)|5HY/W101-E059|3|眼鏡で勉強 中野 五月|Studying in Glasses, Itsuki Nakano|
|[5HY/W101-037](https://ws-tcg.com/cardlist/?cardno=5HY/W101-037)|5HY/W101-E037|4|努力の結実 中野 五月|Fruits of Labor, Itsuki Nakano|
|[5HY/W101-075](https://ws-tcg.com/cardlist/?cardno=5HY/W101-075)|5HY/W101-E075|4|理想の教師像|Ideal Image of a Teacher|
|[5HY/W90-079](https://ws-tcg.com/cardlist/?cardno=5HY/W90-079)|5HY/W90-E079|4|母の墓前にて|Visiting Her Mother's Grave|

## 覆盖

原八套的 73 是按卡位加权的顶层 Act 项次。下表静态列为不同顶层能力数及加权项次，xingta 另有一项旧授予。绑定和表示按牌组内不同能力计，跨牌组重复计。改前 16 项、35 卡位，改后 48 项、46 个卡号项次、99 卡位。每项均受控验证菜单、Actor mask、投影、六世界与串行比较、支付及效果返回。未穷尽分支。原八套卡位 33 → 74。

|牌组|静态/加权|绑定前→执行后|卡号前→后|卡位前→后|模型表示|自然菜单¹|送搜²|发动/事件³|未支持|就绪|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|tuizi|4/5|4→4|4→4|5→5|4|22|22|0/0|0|CONDITIONAL|
|xingta|7/13|8→8|8→8|16→16|8|66|30|3/0|0|CONDITIONAL|
|airen_v2|3/12|3→3|3→3|12→12|3|36|71|23/0|0|CONDITIONAL|
|hyj|5/12|0→5|0→5|0→12|5|73|44|7/0|0|CONDITIONAL|
|mxd|5/9|0→4|0→4|0→7|4|33|37|5/1|1|CONDITIONAL|
|8yfc|2/3|0→2|0→2|0→3|2|9|6|0/0|0|CONDITIONAL|
|8ytjll|2/5|0→2|0→2|0→5|2|20|22|3/0|0|CONDITIONAL|
|gay|7/14|0→7|0→7|0→14|7|108|62|7/0|0|CONDITIONAL|
|jukufll|3/6|1→2|1→2|2→3|2|15|12|1/3|1|CONDITIONAL|
|wuyue|5/12|0→4|0→3|0→8|4|45|10|2/0|1|CONDITIONAL|
|tdc|5/8|0→5|0→4|0→6|5|16|1|1/0|0|HOLD|
|dct|2/8|0→2|0→2|0→8|2|44|28|3/1|0|CONDITIONAL|

1. 纯模型 24 局实战菜单共 487 个 Act 选项。首版钩子把模拟分支也计入 v4 的 offers、event_offers、event_returns，故不使用这三项，整批精确菜单量未知。工具已限根引擎，未重跑。
2. 双方 v4 的 24 局实战根成功送搜 Act 345 项次，所有动作成功搜索分支 50,832 个。两列分母不同，不能相除。
3. 48 局含失败局，根引擎记录 55 次启动支付、55 次效果返回、5 次事件。有效局中启动 53 次。81 次临时授予，110 次授予自动触发，6 次 OnUseAct，12 次交换联动触发，3 次回忆登场触发。效果返回不证明所有目标和数值正确。没有生产训练标签。

## 机制验证

- trainer/sim/cards.py 识别带花括号的无冒号 Act。静态库扫描 25 行候选，开发池仅命中 [DCT/S86-081](https://ws-tcg.com/cardlist/?cardno=DCT/S86-081)。官方确认支付 1 并送直立自身入回忆。dct 顶层 1 → 2。嵌套延迟程序保留所属关系。
- python_acts.py 保留历史指纹和编号，已登记语义漂移仍拒绝。新角色按指令组合、参数、条件、来源、费用及授予子程序筛选，编号沿用定义块序号，摘要另存。歧义拒绝，定义改序需要重新核对编号。支持有限 DSL 组合。三项未开放为 BDY/W135-036 多目标集中、SFN/S108-T01 授予子程序缺失、5HY/WE43-34 后列攻击缺动作表达。
- rules.py、effects.py、state.py 复用费用计划，检查来源、姿态和次数，保留合法空目标。支持库存、横置、自退、其他角色、弃牌筛选、时计、回忆、联合及可选支付。指定二选一与洗回支付已补。标记转库存由效果执行，未泛化到任意标记费用。自动效果仍有未知程序。
- 仅对已知自身模板的动态 Act 绑定，外来授予及同模板多份独立选择仍需扩展。12 套无 HandAction 自然样本。编码 3 显式启用的合成单一弃自身抽牌通过，编码 2 不开放，未认证手牌主动六世界。助太刀有独立防御入口。[官方综合规则 2.5](https://en.ws-tcg.com/wordpress/wp-content/uploads/WeissSchwarz_EN_Comprehensive_Rules_v1.66-150915.pdf#page=3) 允许无额外限制的反击图标事件在自己 Main 使用。
- live_search.py、native_arena.py、native_sync.py 和 native_replay.py 区分仿真帧、历史回放与原生支付证据。未新增原生认证。旧 checkpoint 及 schema-v3 加载成功。历史固定菜单选择 100/100 一致。新规则两根后续分支变化，涉及新增 Main 动作及 TotalLevel 修复，串行与合批一致。旧帧等价测试最终通过。
- jukufll 四事件受控跑通，含无文本程序、磨牌、回收、伤害、库存干扰、反击及事件联动。自然只用三次事件，未命中 OnUseEvent。wuyue 双启动、经验、首次启动加魂及战力、手牌上限、标记和授予受控通过。tdc 电源合法横置登场、回复、再竖置、缺目标、联合支付及多段伤害通过，完整终结序列未认证。dct 覆盖集中、交换、延迟返回、来源离区再进失效、标记转库存、记忆条件与反击目标。尚无全量原生时点证据。

## 工程与数据

冻结种子 1881000000–1881000023，同种子换席，第一席先攻，每套各四次先后手。前 12 对双方 K6 WorldChecked，后 12 对纯模型。6 进程、CPU 单线程，约 212 秒。两局 tdc 先手对 wuyue 和 dct 分别记录 19、70 次搜索失败并退回父模型，未保留逐次失败栈，不能归因于单一程序。无记录到的非法动作、部分支付、未知胜者、异常退出、截断、教师或启发式代打。五类窗口各 24 次隐藏区置换与分支逆序抽查通过。资产前后 85/85。

训练默认关闭。training_gate 的 unverified program 表示执行过但未充分认证，unverified menu 表示场上存在未绑定顶层程序，不能推断当时付得起。实际未支持命令、条件、费用和非法结算分开处理。2 局 REJECT，6 局 EXCLUDE_INCOMPLETE，23 局 REVIEW，17 局 UNCERTIFIED。后两类也不自动放行。另有 PRS/S138-007 GiveFacing、PRS/S138-024 应援再演等缺口。成本选项、ChangeRested、洗回、单选和按等级应援修复均在冒烟后完成，不改写该批。后续先定位 tdc 搜索失败并保留逐分支证据，再独立验收。语义编码可读取 capabilities.json 的命令树、区域、费用、次数、时机和授予，需补程序版本、实例生命周期与支付选择标签。

引擎 111/111 零跳过，新专项 23/23。首次核心 378 项有两项旧轨迹差异，扩至 387 项后有一次费用错误和一项旧等价失败。修复后定向复跑支付及新增 35 项、历史等价 1 项均通过，未在最终状态再全跑 387 项。早期夹具误用舞台区 owner、遗漏再演应答和费用对象、未处理生成器正常返回、漏计高潮加成，保留原始失败记录。

证据 D:/temp/ws-d11-native-9bfda18/r188/。plan.json、before.json、inventory.json、games.jsonl 为批次证据，controls.json、capabilities.json、summary.json 为最终受控和汇总。compat.json 在历史 TotalLevel 兼容修正前生成，最终旧帧测试见 archive.log。项目 Python 3.11 与 R187 环境，入口依次为 python -B tools/r188.py freeze、tools/r188_controls.py、tools/r188.py smoke、tools/r188_compat.py、tools/r188_summary.py。保留原目录。核心沿用 R187 套件，另加 test_act_map、test_act_probe、test_r188。
