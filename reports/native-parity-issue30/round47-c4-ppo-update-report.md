# WS-AI R47-C-4 Fourth Controlled PPO Update Report (`eps=0.0`)

- **Completed At (UTC)**: `2026-12-16T10:09:57.437011+00:00` | **Elapsed**: `84.0 s` | **Status**: **PASS**
- **Provenance**: `feat/r47-c4-ppo-update` @ `0f755c519106b30a34b930573ce438b321ce6c6b` (`git_dirty=False`), script SHA256 `492bd521eb03a2a47d5cb7f4cf1ea6fa252e23042f7d11d2034ab7b7d01e38fb`
- **Candidate Checkpoint**: `r47_ppo_update_0004_candidate.pt` (`SHA256: cf4239a4019d98b095f4b1559529f08511dc51731e600f837039a0be1b2a1824`, policy version `hierarchical_v1:eps=0.0000:c33b25e29b329d0e`, `is_production_checkpoint=False`)

## Training Metrics (`2` Epochs / `828` Mini-batches, `bs=128`, `eps=0.0`, `ent_coef=0.01`)

| Metric | Value | Gate |
|---|---:|---|
| Epochs / Steps / KL Early-Stop | `2` / `828` / `False` | `<= 2` / `<= 900` |
| Actor Loss / Critic Loss (mean) | `-0.006207` / `0.012759` | `value <= 2.0` |
| Approx KL (mean / max / last) | `0.001057` / `0.002571` / `0.001234` | `<= 0.015` |
| Clip Fraction (mean / max) | `0.018371` / `0.078125` | `<= 0.35` |
| Ratio Range (min / max) | `0.600108` / `1.527623` | `[0.50, 2.00]` |
| Actor / Critic Param L2 Delta | `0.275767` / `0.376833` | `<= 0.50` / `<= 0.50` |
| Policy Entropy (before -> after) | `0.546686` -> `0.538503` | no collapse |
| Category Entropy (before -> after) | `0.138533` -> `0.133945` | no collapse |
| Value MSE vs GAE Return (before -> after) | `0.105721` -> `0.101641` | improved |
| Explained Variance (before -> after) | `0.697753` -> `0.708520` | improved |
| 8-Game Natural Smoke Test (`eps=0.0`) | `8/8 PASS` | `8/8` |
| All 9 Historical Checkpoints Unchanged | `True` | `True` |

## Per-Epoch Breakdown

| Epoch | Steps | Actor Loss | Critic Loss | Approx KL (mean/max) | Clip Frac | Actor L2 Delta | Critic L2 Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Epoch `1` | `414` | `-0.005798` | `0.012825` | `0.000807` / `0.002326` | `0.012983` | `0.196199` | `0.245476` |
| Epoch `2` | `414` | `-0.006616` | `0.012693` | `0.001306` / `0.002571` | `0.023758` | `0.275767` | `0.376833` |
