# WS-AI R47-C-3-Data — 1,024-Game Fresh On-Policy Rollout Report (`eps=0.05`)

- **Completed At (UTC)**: `2026-12-16T05:46:47.784321+00:00` | **Elapsed**: `106.13 s`
- **PPO Admission Verdict**: **`PASS`**
- **Runner Provenance**: `feat/r47-c3-data` @ `dee3b7544fc19637c2ff7f03432e25bcd2b68fcc` (`git_dirty=False`), script SHA256 `ace0c8fd2388f5fd49b9b6d168e269889177367435f16530ed7d718cd01968a5`
- **Behavior Model**: `r47_ppo_update_0002_candidate.pt` (`SHA256: db62414ec5fdb4b72c861386419e4b04eff3543be01fb4fb624325ed75e9e39c`), policy version `hierarchical_v1:eps=0.0500:3850c211c288b77a`

## Key Audit Metrics

| Metric | Value | Requirement |
|---|---:|---|
| Games Completed / Terminated / Admitted / Replayed | `1024` / `1024` / `1024` / `1024` | `1024 / 1024 / 1024 / 1024` |
| Total Learner Transitions / Episode ESS | `52617` / `993.44` | — |
| 16-Cell Balance (`64` each) | `True` | `True` |
| Historical Seed Overlap (vs `3728` seeds) | `0` | `0` |
| `category_mix_eps` / Policy Version Unique | `[0.05]` / `1` | `[0.05]` / `1` |
| Max Old LogP Error / Max Old Value Error | `6.83e-08` / `0.00e+00` | `<= 1e-5` |
| Max GAE Adv Error / Max GAE Return Error | `0.00e+00` / `0.00e+00` | `<= 1e-12` |
| Illegal / Unknown / Receipt / Ownership Errors | `0 / 0 / 0 / 0` | `0` |
| All 8 Historical Checkpoints Unchanged | `True` | `True` |

## Stratified Breakdown

| Stratum | Episodes | Wins | Win Rate | Transitions | Mean V | Mean MC | Mean MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `deck:bd2` | `512` | `83` | `16.21%` | `25541` | `-0.5103` | `-0.5383` | `0.2851` |
| `deck:xingta` | `512` | `335` | `65.43%` | `27076` | `+0.2062` | `+0.2371` | `0.4458` |
| `seat:P1` | `512` | `217` | `42.38%` | `26474` | `-0.1474` | `-0.1257` | `0.3831` |
| `seat:P2` | `512` | `201` | `39.26%` | `26143` | `-0.1567` | `-0.1755` | `0.3478` |
| `turn:first` | `512` | `208` | `40.62%` | `26485` | `-0.1598` | `-0.1512` | `0.3577` |
| `turn:second` | `512` | `210` | `41.02%` | `26132` | `-0.1443` | `-0.1500` | `0.3732` |
| `opp:selfplay` | `512` | `255` | `49.80%` | `25900` | `-0.0901` | `-0.0059` | `0.4029` |
| `opp:heuristic` | `512` | `163` | `31.84%` | `26717` | `-0.2139` | `-0.2953` | `0.3281` |
| `heuristic:bd2` | `256` | `18` | `7.03%` | `12648` | `-0.5637` | `-0.6837` | `0.1662` |
| `heuristic:xingta` | `256` | `145` | `56.64%` | `14069` | `+0.1358` | `+0.0932` | `0.4900` |
| `selfplay:bd2` | `256` | `65` | `25.39%` | `12893` | `-0.4568` | `-0.3928` | `0.4041` |
| `selfplay:xingta` | `256` | `190` | `74.22%` | `13007` | `+0.2766` | `+0.3809` | `0.4016` |
