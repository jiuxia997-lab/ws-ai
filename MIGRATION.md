# 开发目录统一记录

## 当前入口

- Git 仓库与主项目根目录为 `D:\Weiss Schwarz CH-0.6\trainer`。
- 当前规则引擎位于根目录下的 `trainer/sim/`，特征与桥接代码位于 `trainer/python/`，模型位于 `trainer/models/`，实验报告位于 `reports/`，牌表位于 `decks/`。
- 原入口 `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay` 是指向仓库根目录的 Windows 目录联接。从两个入口进入都会访问同一份文件，并发现同一个 `.git`。
- 按用户后续要求，`emilia_selfplay/`、`fixed_engine/` 和根目录 `sim/` 已从工作区与后续版本移除，旧内容可从 Git 历史读取。根目录 `python/`、`models/`、`plugin/` 保留历史桥接内容；唯一开发引擎为 `trainer/sim/`，清理清单见 `LEGACY_REMOVAL.md`。

此次迁移由用户于 2026-12-10 授权，主项目直接纳入 Git 的分支提交流程。用户随后明确选择关闭定时自动提交，本机 `WS-AI autosave` 已禁用并停止；AI 在完成修改与验证后提交、推送，用户在网页创建和合并 PR。

## 迁移校验

迁移前对主项目全部 423 个文件计算了 SHA256，并确认不存在指向其他目录的联接或单个超过 50 MB 的文件。仓库中已有的四个同路径牌表与主项目逐字节相同，其他主项目文件没有覆盖同路径的现有文件。

所有文件复制到仓库后逐一通过校验，随后将原目录移入备份并建立目录联接。通过原路径运行 `git rev-parse --show-toplevel` 得到 `D:/Weiss Schwarz CH-0.6/trainer`。两条路径下的 `trainer/sim/rules.py` 的 NTFS 文件标识同为 `0x00000000000000000012000000015e86`。

迁移后发现 `first_diff.py` 原先通过源码的上级目录推导原生观测日志位置。已将其默认值明确为原来的 `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaViewer`，其他电脑或其他日志目录可继续通过 `--viewer-root` 指定。

迁移后验证通过以下检查。

- 原引擎测试 67 项，0 跳过。
- Arena 测试 4 项。
- 等级选择测试 5 项。
- 恢复修复专项测试 7 项，在原入口下运行。
- 首差工具按原默认日志目录执行，15 个效果对照样例全部匹配，扫描到 627 对原生效果边界。该检查覆盖固定效果样例，完整对局回放仍按原验收目标推进。
- 四副牌表与训练 manifest 哈希一致。
- `reports/recovery-baseline-2026-12-10/manifest.json` 记录的源码哈希与当前源码一致。

新增原始训练数据继续按 `data/` 忽略规则排除。实验报告目录内的 JSONL 作为可追溯记录入库，Python 缓存、运行日志和性能剖析二进制保留在本地。

## 备份与恢复

- 完整迁移前主目录位于 `D:\temp\EmiliaSelfPlay-before-unify-20261210`。
- 原始 423 个文件的哈希清单位于 `D:\temp\emilia-unify-manifest-20261210.json`。
- 该备份属于恢复材料，后续开发使用仓库根目录。

若需要恢复原来的物理目录，先停止使用旧入口的训练或工具，检查旧入口的 `LinkType` 必须为 `Junction`，且 `Target` 必须等于本仓库根目录。移除目录联接本身后，将上述完整备份恢复到原位置。恢复前应保留迁移后的新改动，避免丢失此后产生的工作。

## 后续使用

从仓库根目录开始工作，先更新 `main`，再创建功能分支。正常开发与提交直接修改 `trainer/`、`reports/` 和 `decks/`，完成后推送功能分支并由用户合并 PR。

```powershell
cd "D:\Weiss Schwarz CH-0.6\trainer"
python -B -X utf8 trainer\sim\test_engine.py --game-root "D:\CyberWS CH-0.7"
.\tools\selfcheck.ps1
```

其他电脑克隆后可直接使用仓库内的相对路径，并通过参数指定游戏资源目录。Windows 目录联接是本机的兼容入口，在其他电脑上可以按需要配置。

后续复查与启动修复见 `reports/migration-audit-2026-12-10/README.md`。原迁移校验和 4224 局恢复基线继续作为历史记录保留。本轮修正了 `selfplay.py` 的入口路径，源码指纹随之变化；旧版本检查点不能直接绕过 `--resume` 校验，应使用 `--init` 另建输出。
