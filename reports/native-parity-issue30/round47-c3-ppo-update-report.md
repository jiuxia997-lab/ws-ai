# WS-AI R47-C-3 Third Controlled PPO Update Report

- **Completed At (UTC)**: `2026-12-16T07:38:01.836764+00:00` | **Elapsed**: `94.16 s` | **Status**: **PASS**
- **Provenance**: `feat/r47-c3-ppo-update` @ `e3adf0acb86dda1ddd59c2ddeab7bc0c1160d9ae` (`git_dirty=False`), script SHA256 `3dad3cfd8bbd72037cec4e52813bfa52427ab72b4778edd0f11ba32cd178f614`
- **Candidate Checkpoint**: `r47_ppo_update_0003_candidate.pt` (`SHA256: 9432d6f0f335ed8172a1e26e81f628f6a89315e6b08da2325772ba279ea8b7f0`, policy version `hierarchical_v1:eps=0.0500:6beff4a88ed27850`, `is_production_checkpoint=False`)

## Training Metrics (`2` Epochs / `824` Mini-batches, `bs=128`, `eps=0.05`)

| Metric | Value | Gate |
|---|---:|---|
| Epochs / Steps / KL Early-Stop | `2` / `824` / `False` | `<= 2` / `<= 900` |
| Actor Loss / Critic Loss (mean) | `-0.007232` / `0.013028` | `value <= 2.0` |
| Approx KL (mean / max / last) | `0.001028` / `0.003079` / `0.003079` | `<= 0.015` |
| Clip Fraction (mean / max) | `0.016033` / `0.078125` | `<= 0.35` |
| Ratio Range (min / max) | `0.651157` / `1.676439` | `[0.50, 2.00]` |
| Actor / Critic Param L2 Delta | `0.348566` / `0.415652` | `<= 0.50` / `<= 0.50` |
| Policy Entropy (before -> after) | `0.660755` -> `0.656208` | no collapse |
| Category Entropy (before -> after) | `0.248080` -> `0.241461` | no collapse |
| Value MSE vs GAE Return (before -> after) | `0.108431` -> `0.103818` | improved |
| Explained Variance (before -> after) | `0.667949` -> `0.682749` | improved |
| 8-Game Natural Smoke Test | `8/8 PASS` | `8/8` |
| All 8 Historical Checkpoints Unchanged | `True` | `True` |
