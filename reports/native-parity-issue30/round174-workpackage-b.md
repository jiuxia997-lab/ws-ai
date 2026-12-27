# R174 工作包 B · COMPLETE

基线 perf/r174-cpu-02 的 f6cbba5，实施提交 1e37cd4。分支 feat/r174-b-native-v4。原始证据及 [summary.json](<D:/temp/ws-d11-native-9bfda18/human_play/r174_b_v4/summary.json>) 位于 D:/temp/ws-d11-native-9bfda18/human_play/r174_b_v4。未启动正式比赛或训练。

## 真人对战

在本机双击仓库根目录 Play-R174-V4.cmd，等待独立 CH-0.7 游戏窗口自动进入对战。真人 P1 默认 mxd，P2 默认 tuizi。单局结束后控制台显示结果和统计。每次只开一个实例，保留控制台到结算结束。中途退出会保留未完成记录。无需启动原始游戏。

在仓库根目录可运行以下命令。牌名取 decks/ch07 下的文件名，省略 .txt，必须为 50 张。权重仅接受冻结的 R171c H_yn_all3，--model 可指定同一权重的其他副本。

~~~powershell
.\Play-R174-V4.cmd --p1 mxd --p2 tuizi --backend auto
.\Play-R174-V4.cmd --p1 mxd --p2 tuizi --backend serial
.\Play-R174-V4.cmd --help
~~~

auto 使用 make_search 和 POLICIES["v4"]，K=6，最多五个候选。serial 用于定位。真人对局按 human_ 时间戳归档。遇到异常请查看控制台打印的目录、unity-player.log、ws_train.log 和 dispatch.jsonl。保留未归档日志时服务会拒绝覆盖。真人入口参数解析已验证，未进行人工操作实测。

## 工程与验证

将 gates15 存档的隔离协议增量引入 trainer/plugin。复制 gates12 客户端到新目录 client，独立 src、obj 和 build。使用 D:/temp/ws-d11-native-9bfda18/dotnet/dotnet.exe build 对 src/WsTrainPlugin.csproj 执行 Release 构建，GameClient 指向新 client。启动器校验已部署 DLL 指纹。两局通过 Play-R174-V4.cmd --smoke --seed 加下表种子的同一 Python 入口执行。P1 为原生 V6，P2 为受控模型。双方牌表实装摘要吻合。

|种子|先手|决策|标准搜索/多选|改变先验|效果续算|结果|
|---|---|---:|---:|---:|---:|---|
|1917440174|P2|118|54/54|14|14|P2 胜，15 回合|
|1917440173|P1|116|60/60|15|16|P2 胜，12 回合|

标准搜索合计 114 次，决策服务耗时均值 181.85 ms，P95 471.65 ms，P99 546.78 ms。六行 Actor 调用 1355 次，六行 Critic 调用 311 次，另有部分批次。30 个挂起窗口沿用原三采样效果边界续算，12 次改变先验。共 55 个单选。受控席已监测教师、未表示动作、禁止回退、非法动作及回执不一致均为零。两局仅验证工程接入。

B57 与 B59 分别绑定攻击 18 和 19，双方 UID 为 166/89、157/65。B57 拒付，替换 65 在搜索前拒绝。B59 支付，A106 选择索引 11。公共过渡检查覆盖助太刀、Stock、思出、回手、公开翻牌与回收。旧 E89 通过。第二局首次离线检查把槽位索引重复算作区域，保留原始记录，修正索引处理后两局严格复测通过。最终服务离线复算 234/234 一致，排除计时。A95 已知随机分支预测计数失配保留。

核心 unittest 248/248，test_engine.py 111/111 零跳过，test_r174_native_v4 7/7。历史 probe_tests、review13 各跑三份 build2，review14、review15 各一组，共 80 项次通过。两代效果程序 247 条核验通过。protected() 前后 85/85。

## 后续接口和限制

R175 可复用 tools/r174_native_v4.py 的 decide(search, frame, ids) 和 GateEpisode。标准窗口通过 r174_audit_livesearch_v4.make_search 创建每席实例。保留 decision、execution、sync_return、dispatch 和分支统计，离线 TX 不进入决策。遇到未支持的挂起程序会记录 blocked_effect 并保留模型先验，未表示的原生决策拒绝执行。

仅验证 mxd 对 tuizi 和 P2 受控。候选与模型路径统一，程序认证仍受现有静态目录和效果支持范围限制。新牌组可能触发不支持的窗口或结算后审计拒绝。复杂刷新、攻击中离场、未覆盖 PlayEvent 和完整回合恢复未认证。旧日志无独立攻击声明或完整思出令牌。保留 Gate C 既有边界。
