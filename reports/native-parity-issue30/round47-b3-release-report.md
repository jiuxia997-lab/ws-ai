# WS-AI R47-B3：Independent Critic 正式 Checkpoint 发布报告

- **发布日期**：2026-12-16
- **发布结论**：**`PASS`**（正式发布成功；本轮仅发布已验证权重，未执行任何学习、微调或 PPO，未推送远程，未进入 R47-C）

---

## A. 发布身份

| 字段 | 值 |
|---|---|
| Git 分支 | `feat/r47-critic-release-b3` |
| 原始基线 HEAD（已验证训练来源提交） | `2c338bc15516860171503fc62f9450b812456554` |
| 正式发布提交 SHA | 见仓库外独立发布清单 `D:/temp/ws-d11-native-9bfda18/r47/R47-B3/manifest.json`（遵循 Git 内容寻址原则，提交完成后写入） |
| 原始候选模型路径 | `D:/temp/ws-d11-native-9bfda18/r47/R47-A2-EXT/candidate/r47_critic_independent_encoder_candidate.pt`（原样保留） |
| 原始候选模型 SHA256 | `646d4521d650494e41201a6726963e42d62e46bf1b3d6ad5164800f24b8b91c5` |
| 正式 Checkpoint 路径 | `D:/temp/ws-d11-native-9bfda18/r47/R47-B3/model/r47_critic_independent_encoder.pt` |
| 正式 Checkpoint SHA256 | `749bb4eb5b14a93a1001880d0d8b651da0220bb5eb782a8f2f1943b33e94e607` |
| 正式 Checkpoint 文件大小 | `212,726` bytes |
| 发布状态 | `is_production_checkpoint = True`, `release_status = "released"`, `model_version = "r47-b3-v1"` |

---

## B. 模型身份（从实际加载模型实时读取）

| 字段 | 实测值 |
|---|---|
| 策略架构版本 | `hierarchical_v1`（`feature_schema_version = 2`，`action_encoding = 2`，`independent_critic_encoder = True`） |
| 输入维度 / 词表 | `state_dim = 122`，`action_dim = 114`，`card_vocab_size = 79` |
| Actor 专属参数数量 | `20,854` |
| Shared Encoder (`state_encoder`) 参数数量 | `11,808` |
| Independent Critic Encoder (`critic_encoder`) 参数数量 | `11,808` |
| Critic Head (`critic`) 参数数量 | `6,273` |
| 总参数数量 | `50,743`（Buffer 数量：`0`，全部张量有限无 NaN/Inf） |
| 训练来源 | R47-A2-EXT（独立审计结论 `PASS`，8/8 强验收通过），训练代码已核实对应 `2c338bc15516860171503fc62f9450b812456554`（原候选元数据记录提交前父基线 `f83b6e29cf06649198a724d994734608cb045a6e`） |
| 训练数据规模 | 1,024 局四因素平衡自然对局（832 局开发集训练/验证，192 局独立最终测试） |
| MC Return 配置 | `gamma = 0.99`，`use_env_step_discount = False`（$G_t = 0.99^{T-1-t} r_T$），`best_epoch = 2` |

---

## C. 权重逐 Tensor 一致性证明

候选模型与正式发布模型全部 **`15 / 15` 个张量** 逐项比对结果：**`all_tensors_exact_equal = True`**（`torch.equal == True`、dtype 与 shape 全部一致，详情见 `provenance/tensor-equivalence.json`）。

| 模块 | 基准 SHA256 | 正式发布模型 SHA256 | 一致 |
|---|---|---|---|
| `actor_exclusive` (vs `r45_bc_best.pt`) | `660f4519288d6c407a0bc3cc41ed474a6af1a74293022ecaea7bd861c0fc472f` | `660f4519288d6c407a0bc3cc41ed474a6af1a74293022ecaea7bd861c0fc472f` | **EXACT MATCH** |
| `state_encoder` (vs `r45_bc_best.pt`) | `5cbd1d1f220ef393979987778fba8201d7dae62b387e46b8e71cab4319a9b20f` | `5cbd1d1f220ef393979987778fba8201d7dae62b387e46b8e71cab4319a9b20f` | **EXACT MATCH** |
| `critic_encoder` (vs 候选模型) | `5a8b6b2bbd1a2e9a99941628ae5b97e9388a133195ff36af2d821b5a3b6c4a65` | `5a8b6b2bbd1a2e9a99941628ae5b97e9388a133195ff36af2d821b5a3b6c4a65` | **EXACT MATCH** |
| `critic_head` (vs 候选模型) | `35c32cdc644765a21fc60783368424b6f6b321654d58f7cad0432dd74c03b793` | `35c32cdc644765a21fc60783368424b6f6b321654d58f7cad0432dd74c03b793` | **EXACT MATCH** |
| `non_critic_buffers` (vs `r45_bc_best.pt`) | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | **EXACT MATCH** |

---

## D. 正式加载验证与 Actor 冻结证明

- **保存方式**：`ppo_trainer.atomic_save_checkpoint()`（同目录临时文件 + `flush` + `os.fsync` + 关闭句柄 + `os.replace` 原子替换）。
- **双次正式加载验证**：
  1. 候选模型经 `arena.load_checkpoint(..., deck_signature=...)` + `arena.build_model_from_checkpoint()` 加载通过。
  2. 正式 Checkpoint 经 `arena.load_checkpoint(..., deck_signature=...)` + `arena.build_model_from_checkpoint()` + 显式 `load_state_dict(..., strict=True)` 重载通过：`missing_keys = []`，`unexpected_keys = []`。
- **192 局全部 `10,312` 条验证输入输出一致性**（正式模型 vs `r45_bc_best.pt` 及候选模型）：
  - `max_actor_logp_delta = 0.0`
  - `max_actor_prob_delta = 0.0`
  - `max_actor_cat_logit_delta = 0.0`
  - `max_actor_act_logit_delta = 0.0`
  - `max_critic_value_delta_vs_candidate = 0.0`

---

## E. 五份历史 Checkpoint 保护

| 模型 | 发布前 SHA256 | 发布后 SHA256 | 状态 |
|---|---|---|---|
| `r19-test-v2.pt` | `fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e` | `fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e` | **UNCHANGED** |
| `r44_init_frozen.pt` | `2c35e3342de4d7cc4ff59abaa69dd040f539b0470cfbc57ffcb22ddd00d9c3a3` | `2c35e3342de4d7cc4ff59abaa69dd040f539b0470cfbc57ffcb22ddd00d9c3a3` | **UNCHANGED** |
| `r45_bc_best.pt` | `2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe` | `2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe` | **UNCHANGED** |
| `r45_bc_final.pt` | `fbd92a0811fa873ff82a669ad8087c419b9844dccaf6d691f32d3b333b235b51` | `fbd92a0811fa873ff82a669ad8087c419b9844dccaf6d691f32d3b333b235b51` | **UNCHANGED** |
| `r47_critic_warmed.pt` | `eabdf71be40884c3e81caa1308c7639ff0e997bd3a77f8fd3810d2e879ed3961` | `eabdf71be40884c3e81caa1308c7639ff0e997bd3a77f8fd3810d2e879ed3961` | **UNCHANGED** |

---

## F. 回归测试与新增专项测试结果

| 测试套件 | 结果 |
|---|---|
| `trainer/sim/test_r47_b3_release.py`（新增 R47-B3 发布专项测试） | **10 / 10 PASS** |
| `trainer/sim/test_r47_collect.py` | **5 / 5 PASS** |
| `trainer/sim/test_r46_ppo_pipeline.py` | **13 / 13 PASS** |
| `tools/verify_round42.py` | **12 / 12 PASS** |

---

## G. 尚存的非阻塞 P2 事项（来自 R47-A2-EXT 独立审计）

- **P2-4（已于本轮处理）**：候选模型原始元数据中的 `git_sha` 已在正式发布元数据中显式补充 `verified_training_source_git_sha = 2c338bc15516860171503fc62f9450b812456554`（同时保留 `original_candidate_git_sha = f83b6e29...` 作为历史溯源），正式发布提交 SHA 写入独立 `R47-B3/manifest.json`。
- **P2-1（后续实验建议）**：未来最终测试实验建议将“模型训练冻结”与“测试集解封评估”拆分为两个独立 CLI 进程以提供进程级物理隔离证据。
- **P2-2（后续实验建议）**：后续对照实验建议同步保存 `C_shared` 参考权重以便离线重推理。
- **P2-3（吞吐口径记录）**：引用 R47-A2-EXT 纯采集 `888.3` / 纯重放 `716.15` 局/分钟有效吞吐时，应注明其不含约 `7.543s`（7.88%）进程池初始化与调度开销（端到端真实墙钟为 `321.0` 局/分钟）。

已立即停止，等待用户对下一阶段（R47-C）的明确授权。
