# WS-AI R47-C-4-Data — 1,024-Game Fresh On-Policy Rollout Report (`eps=0.0`, 12 Workers)

- **Completed At (UTC)**: `2026-12-16T08:54:19.491096+00:00` | **Total Wall**: `81.24 s` (steady `72.09 s`, **`14.2 games/s`**, `+22.2%` vs 8W)
- **PPO Admission Verdict**: **`PASS`**
- **Runner Provenance**: `feat/r47-c4-data` @ `62be998da712e23eb7aaefba67d6d3cef8cfd6ba` (`git_dirty=False`), script SHA256 `48400fef44977aceaa2d0950a5eeb237eee9c13a4ccf3c549dff0e82416bc44e`
- **Behavior Model**: `r47_ppo_update_0003_candidate.pt` (`SHA256: 9432d6f0f335ed8172a1e26e81f628f6a89315e6b08da2325772ba279ea8b7f0`), policy version `hierarchical_v1:eps=0.0000:6beff4a88ed27850`

## Key Audit Metrics

| Metric | Value | Requirement |
|---|---:|---|
| Games Completed / Terminated / Admitted / Replayed | `1024` / `1024` / `1024` / `1024` | `1024 / 1024 / 1024 / 1024` |
| Total Learner Transitions / Episode ESS | `52896` / `996.81` | — |
| 16-Cell Balance (`64` each) | `True` | `True` |
| Historical Seed Overlap (vs `8488` seeds) | `0` | `0` |
| `category_mix_eps` / Policy Version Unique | `[0.0]` / `1` | `[0.0]` / `1` |
| Max Old LogP Error / Max Old Value Error | `6.75e-08` / `0.00e+00` | `<= 1e-5` |
| Max GAE Adv Error / Max GAE Return Error | `0.00e+00` / `0.00e+00` | `<= 1e-12` |
| Illegal / Unknown / Receipt / Ownership Errors | `0 / 0 / 0 / 0` | `0` |
| All 9 Historical Checkpoints Unchanged | `True` | `True` |
| Workers / CPU Peak / Tree RSS Peak / Retries | `12` / `74.3%` / `5074.5 MB` / `0` | Stable |

## Stratified Breakdown

| Stratum | Episodes | Wins | Win Rate | Transitions | Mean V | Mean MC | Mean MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `deck:bd2` | `512` | `93` | `18.16%` | `25773` | `-0.4865` | `-0.5059` | `0.3003` |
| `deck:xingta` | `512` | `371` | `72.46%` | `27123` | `+0.2885` | `+0.3475` | `0.4082` |
| `seat:P1` | `512` | `224` | `43.75%` | `26367` | `-0.0982` | `-0.1027` | `0.3594` |
| `seat:P2` | `512` | `240` | `46.88%` | `26529` | `-0.0997` | `-0.0558` | `0.3490` |
| `turn:first` | `512` | `237` | `46.29%` | `26256` | `-0.1125` | `-0.0626` | `0.3683` |
| `turn:second` | `512` | `227` | `44.34%` | `26640` | `-0.0855` | `-0.0958` | `0.3401` |
| `opp:selfplay` | `512` | `258` | `50.39%` | `25579` | `-0.0569` | `+0.0026` | `0.3680` |
| `opp:heuristic` | `512` | `206` | `40.23%` | `27317` | `-0.1410` | `-0.1611` | `0.3404` |
| `heuristic:bd2` | `256` | `35` | `13.67%` | `13132` | `-0.5092` | `-0.5741` | `0.2529` |
| `heuristic:xingta` | `256` | `171` | `66.80%` | `14185` | `+0.2272` | `+0.2519` | `0.4280` |
| `selfplay:bd2` | `256` | `58` | `22.66%` | `12641` | `-0.4637` | `-0.4378` | `0.3476` |
| `selfplay:xingta` | `256` | `200` | `78.12%` | `12938` | `+0.3499` | `+0.4430` | `0.3884` |
