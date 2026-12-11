# PPO ranking fine-tuning

This package fine-tunes the existing V2 supervised ranking policy without
changing the engine, legal-action generation, state/action encoder, or deployed
model architecture. The actor checkpoint remains compatible with
`DeepLearningAgent`. See the [agent guide](../README.md) for how ranking actors
fit into the game and thesis evaluation.

## Algorithm

- Shared-policy PPO controls both teammates.
- The actor is the existing 270-feature `RankingScorer` initialized from a
  supervised V2 checkpoint.
- A centralized value network sees training-only hidden-card histograms and is
  discarded after training.
- GAE is calculated across complete team-decision trajectories.
- Terminal rewards are `+1` for a win and `-1` for a loss, shared by the team.
- Small potential-based shaping uses safe pawns, safe depth, active pawns,
  safe-entry readiness, and relative progress. There are no direct capture or
  discard rewards.
- Opponents progress from a mixed warm-up to mostly the default advanced
  heuristic. Frozen ranking and historical PPO snapshots limit forgetting.
- The RL team alternates between Team A and Team B every game.
- Periodic model selection uses fixed validation seeds. Final and best-validation
  actors are then tested on a separate seed set to avoid test-set selection bias.

Rollout multiprocessing is optional. It uses the `spawn` start method, CPU
policy copies, deterministic game seeds, and one Torch thread per worker by
default. Start with one worker; increase cautiously after a smoke run.

## Default training parameters

| Setting | Default |
| --- | ---: |
| Games / games per batch | 150,000 / 128 |
| Actor / critic learning rate | 3e-5 / 1e-4 |
| PPO epochs / decision minibatch | 4 / 2,048 |
| Policy clip / value clip | 0.10 / 0.20 |
| Gamma / GAE lambda | 0.997 / 0.95 |
| Entropy coefficient | 0.005 to 0.001 |
| Target KL / gradient norm | 0.01 / 0.50 |
| Supervised-anchor KL | 0.01, decayed to zero by 20% |
| Potential-shaping scale | 0.15 |
| Validation | 500 games every 5,000 games |
| Independent final test | 2,000 games per actor and opponent |

Learning rates decay linearly to 10% of their initial values. The first 15% of
games use the warm-up opponent mix, 15-75% use the main mix, and the final 25%
uses 90% advanced heuristic plus 10% historical snapshots. Capped games are
dropped by default. The swap policy remains the existing heuristic because the
V2 ranking model was trained only for play-loop decisions.

## Recommended full run

```bash
python -m brandi_dog.agents.ppo_ranking.train \
  --initial-model-path data/datasets/imitation_v2/ranking_model_v2.pt \
  --output-dir runs/ppo_ranking_v2_reproduction \
  --total-games 150000 \
  --games-per-batch 128 \
  --rollout-workers 1 \
  --device auto \
  --seed 1
```

For a CPU machine with enough free RAM, test `--rollout-workers 2` and then at
most roughly half the physical CPU cores. Rollout workers always use isolated
CPU models; `--device cuda` only moves PPO optimization to the GPU.

## Smoke run

```bash
python -m brandi_dog.agents.ppo_ranking.train \
  --initial-model-path data/datasets/imitation_v2/ranking_model_v2.pt \
  --output-dir /tmp/brandi_ppo_smoke \
  --total-games 8 \
  --games-per-batch 4 \
  --ppo-epochs 1 \
  --minibatch-decisions 128 \
  --evaluation-games 4 \
  --final-evaluation-games 4 \
  --checkpoint-every-games 4 \
  --snapshot-every-games 4 \
  --evaluation-every-games 4 \
  --rollout-workers 1 \
  --device cpu
```

## Resume

```bash
python -m brandi_dog.agents.ppo_ranking.train \
  --initial-model-path data/datasets/imitation_v2/ranking_model_v2.pt \
  --output-dir runs/ppo_ranking_v2_reproduction \
  --total-games 150000 \
  --resume runs/ppo_ranking_v2_reproduction/checkpoints/trainer_periodic_latest.pt
```

Keep model, output, schedule, and optimizer arguments identical when resuming.

## Outputs

- `run_config.json`: complete reproducible configuration and feature dimensions.
- `training_metrics.csv`: one compact row per PPO batch.
- `evaluation_metrics.csv`: greedy held-out win rates, team-side breakdowns, and
  Wilson 95% confidence intervals plus captures, discards, and safe-pawn metrics.
- `evaluation_games.csv`: compact per-game held-out outcomes and gameplay metrics
  for bootstrap intervals, paired tests, and custom thesis plots.
- `checkpoints/actor_final.pt`: final deployable actor.
- `checkpoints/actor_best_advanced.pt`: best held-out advanced-heuristic actor.
- `checkpoints/trainer_*.pt`: critic and optimizer state for resuming.
- `snapshots/`: bounded historical actor pool used by the opponent curriculum.
- `run_summary.json`: final paths, best validation score, and final evaluations.

Generate a thesis-ready learning curve with:

```bash
python -m brandi_dog.agents.ppo_ranking.plot_training \
  runs/ppo_ranking_v2_reproduction
```

The graph uses held-out greedy evaluation, not noisy exploratory training wins.
