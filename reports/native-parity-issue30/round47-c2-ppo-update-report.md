# WS-AI R47-C-2 Second Controlled PPO Update Report

- **Date (UTC)**: `2026-12-16T04:50:10.331703+00:00`
- **Branch**: `feat/r47-c2-ppo-update` (parent `feat/r47-c2-data` @ `b90aa217ab889b05bd33a380d780b469ba05fe12`)
- **Overall Status**: **PASS**
- **Elapsed Time**: `45.04 s`

## 1. Starting Baseline & Data Provenance

- **Starting Model**: `r47_ppo_update_0001_candidate.pt` (`SHA256: 8e36d1445857b3957d4245d809384910f295a69791b65e95ab14629855b89552`, `policy_version: hierarchical_v1:eps=0.1000:b91f5196ee1f9e7f`)
- **Strict Load**: `strict=True`, `missing_keys = 0`, `unexpected_keys = 0`, all `50,743` parameters finite.
- **Training Data**: `R47-C-2-Data` — 512 fresh On-policy games (seeds `4770001..4770512`, `26,757` learner transitions, `ESS = 493.63`), independent audit `PASS` (`audit_sha256: c7164c3414a474c434af5042074445371d909cfb9476941df6fdd94493004c5a`, `manifest_sha256: a941fb8200fc2aaef02ce5e5c5bc8757a5dc5d992890228704034a840e97341f`).
- **Optimizer Policy**: Scheme B (`Scheme_B_reinit_dual_adam_preserve_all_R47_0001_weights`), Actor `32662` params (`lr=5e-5`), Critic `18081` params (`lr=1e-4`), Dual `StepLR(step_size=1, gamma=1.0)`.

## 2. PPO Epoch 1 Metrics Summary

| Metric | Value | Gate / Reference |
|---|---:|---|
| PPO Epochs Executed | `1` | `== 1` |
| Actor / Critic Optimizer Steps | `419` / `419` | `<= 450` |
| Rolled Back / Early Stopped KL | `False` / `False` | `False` |
| Actor Loss (mean) | `-0.007741` | finite |
| Critic Loss (mean) | `0.013104` | `<= 2.0` |
| Approx KL (max / last) | `0.002986` / `0.001430` | `<= 0.015` |
| Clip Fraction (mean / max) | `0.009248` / `0.078125` | `<= 0.35` |
| Ratio Range (min / max) | `0.783832` / `1.291173` | `[0.50, 2.00]` |
| Actor Grad Norm (mean / max) | `0.371892` / `0.867568` | gate `10.0`, clip `0.5` |
| Critic Grad Norm (mean / max) | `0.045537` / `0.142573` | gate `10.0`, clip `0.5` |
| Actor Param L2 Delta / Max Abs | `0.158352` / `0.005766` | `<= 0.50` |
| Critic Param L2 Delta / Max Abs | `0.402139` / `0.024117` | `<= 0.50` |
| Policy Entropy (before -> after) | `0.746679` -> `0.741056` | no collapse |
| Category Entropy (before -> after) | `0.330481` -> `0.324821` | no collapse |
| Policy LogP Change (mean / max abs) | `0.025124` / `0.245097` | finite |
| Value Pred Change (mean / max abs) | `0.074518` / `0.378354` | finite |
| Value MSE vs GAE Return (before -> after) | `0.112739` -> `0.102920` | improved (`-0.009819`) |
| Explained Variance (before -> after) | `0.659256` -> `0.681962` | improved (`+0.022706`) |

## 3. Candidate Checkpoint & Integrity Verification

- **Candidate Path**: `D:\temp\ws-d11-native-9bfda18\r47\R47-C-2\checkpoints\r47_ppo_update_0002_candidate.pt`
- **SHA256**: `db62414ec5fdb4b72c861386419e4b04eff3543be01fb4fb624325ed75e9e39c` (`634351` bytes)
- **Policy Version**: `hierarchical_v1:eps=0.1000:3850c211c288b77a` (`changed_from_r47_0001 = True`)
- **Strict Reload**: `missing = []`, `unexpected = []`, `reload_exact_equal = True`
- **Forward Contract (64 probes)**: `all_finite = True`, `max_prob_sum_err = 4.172325134277344e-07`, `max_illegal_prob = 0.0`
- **Production Flag**: `is_production_checkpoint = False`
- **Pre-Update Snapshot**: `D:\temp\ws-d11-native-9bfda18\r47\R47-C-2\r47c2_pre_update_snapshot.pt` (`SHA256: 471fdff7c8aa48a19732a0d61e58db3a306bd07634983fa104764e51b58acc95`, `reload_exact_equal = True`)
- **All 7 Prior Checkpoints Unchanged**: `True`

## 4. Regression & Unit Test Suites (7/7 PASS — 75 Checks)

| Suite | Result |
|---|---:|
| `trainer/sim/test_r47_c2_ppo_update.py` | 14/14 PASS |
| `trainer/sim/test_r47_c2_collect.py` | 12/12 PASS |
| `trainer/sim/test_r47_c_prep.py` | 9/9 PASS |
| `trainer/sim/test_r47_b3_release.py` | 10/10 PASS |
| `trainer/sim/test_r47_collect.py` | 5/5 PASS |
| `trainer/sim/test_r46_ppo_pipeline.py` | 13/13 PASS |
| `tools/verify_round42.py` | 12/12 PASS |

## 5. Stop Conditions Observed

- Executed **exactly 1 PPO Epoch** (419 mini-batches); no 2nd epoch, no 3rd PPO update.
- Did **not** start `R47-C-2-Eval`, did **not** promote to production, did **not** push to remote.
- All 7 historical checkpoints verified byte-for-byte unchanged.
