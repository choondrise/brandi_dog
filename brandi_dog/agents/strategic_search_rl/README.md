# Strategic Search RL

This package trains a V2 ranking policy using an offline imperfect-information
search teacher followed by shared-policy PPO. See the [agent guide](../README.md)
for the lobby bots and the other research agents.

## Algorithm

1. Build 80% ordinary decisions, 10% strategically filtered game decisions, and
   10% randomized curated scenarios. Scenario templates cover Ace entry versus
   safe depth, safe entry versus another lap, 7 captures/splits, entry-field
   blocking, and bad pre-entry positions.
2. Admit every engine-legal action. If a non-allied-capture action exists, allied
   captures are suppressed. Equivalent successor states are collapsed.
3. For large 7 sets, use an adaptive ordered-prefix beam and retain six finalists.
4. Sample the hidden hands consistently for every finalist and simulate to the end
   of the current round. Four determinizations are used normally; close decisions
   expand to eight.
5. Score each leaf lexicographically: win, safe-pawn difference, active-pawn
   difference, safe depth, safe readiness, track quality, belief-weighted mobility,
   and legal 7 exposure. Each determinization becomes a tie-aware ordinal action
   target, so lower priorities matter only when higher priorities tie.
6. Distill the soft search distribution into the existing 270-feature V2
   `RankingScorer` initialized from `ranking_model_v2.pt`.
7. Fine-tune both teammate seats with PPO. Terminal win/loss remains the objective;
   fixed strategic potential shaping supplies dense credit, while a small teacher
   cross-entropy term decays from `0.05` to `0.005` over 75% of training.

At inference, `StrategicSearchRLAgent` generates legal actions, groups equivalent
outcomes, suppresses allied captures when alternatives exist, and scores the
remaining actions in one batched model pass. Monte Carlo search is used to
generate the offline teacher data.

## Recommended Run

Use the original supervised V2 model as the clean baseline:

```bash
MODEL=data/datasets/imitation_v2/ranking_model_v2.pt
RUN=data/strategic_search_rl/run_1
```

Generate approximately 20,000 teacher decisions. Generation resumes automatically
from completed shards if the command is interrupted:

```bash
python -m brandi_dog.agents.strategic_search_rl teacher \
  --initial-model "$MODEL" \
  --output-dir "$RUN/teacher" \
  --states 20000 \
  --frontier-size 6 \
  --determinizations 4 \
  --maximum-determinizations 8 \
  --device cuda
```

Distill the teacher. The best validation checkpoint is used for PPO:

```bash
python -m brandi_dog.agents.strategic_search_rl distill \
  --initial-model "$MODEL" \
  --dataset-dir "$RUN/teacher" \
  --output-dir "$RUN/distillation" \
  --epochs 20 \
  --batch-decisions 256 \
  --learning-rate 0.0001 \
  --device cuda
```

Run the advanced-heavy PPO curriculum:

```bash
python -m brandi_dog.agents.strategic_search_rl ppo \
  --initial-model "$RUN/distillation/checkpoints/actor_best_teacher.pt" \
  --baseline-model "$MODEL" \
  --teacher-dataset "$RUN/teacher" \
  --output-dir "$RUN/ppo" \
  --total-games 150000 \
  --games-per-batch 128 \
  --rollout-workers 4 \
  --torch-threads-per-worker 1 \
  --device cuda
```

PPO workers parallelize complete games using spawned processes. Keep one Torch
thread per worker and start with `--rollout-workers 4`; increase only after measuring
CPU and RAM use. Teacher search is intentionally single-process because each worker
would load its own ranking/snapshot models and GPU search workers would compete for
the same device.

The entire sequence is also available as one command:

```bash
python -m brandi_dog.agents.strategic_search_rl pipeline \
  --original-model "$MODEL" \
  --work-dir "$RUN" \
  --teacher-states 20000 \
  --distillation-epochs 20 \
  --ppo-games 150000 \
  --rollout-workers 4 \
  --device cuda
```

## Smoke Run

Validate an environment before starting the full experiment:

```bash
python -m brandi_dog.agents.strategic_search_rl teacher \
  --initial-model "$MODEL" --output-dir /tmp/brandi_teacher \
  --states 10 --shard-size 5 --determinizations 1 \
  --maximum-determinizations 1 --device cpu

python -m brandi_dog.agents.strategic_search_rl distill \
  --initial-model "$MODEL" --dataset-dir /tmp/brandi_teacher \
  --output-dir /tmp/brandi_distill --epochs 1 \
  --batch-decisions 4 --device cpu
```

## Artifacts

- `teacher/manifest.json` and `teacher/shards/*.pt`: resumable float16 feature
  shards, soft targets, search utilities, uncertainty, action counts, and scenario
  categories.
- `distillation/distillation_metrics.csv`: train/validation loss, KL, and teacher
  top-1 agreement by epoch.
- `ppo/training_metrics.csv`: win rate, losses, entropy, KL, teacher agreement,
  candidate counts, captures, discards, safe pawns, and every strategic reward
  component.
- `ppo/evaluation_metrics.csv`: held-out advanced/ranking win rates with Wilson 95%
  confidence intervals.
- `ppo/evaluation_games.csv`: per-game seeds, teams, winners, lengths, and caps.
- `ppo/checkpoints/` and `ppo/snapshots/`: runtime-compatible actor weights and
  resumable trainer state.

Resume PPO with `--resume RUN/ppo/checkpoints/trainer_latest.pt`. Final evaluation
defaults to 5,000 games with teams alternated and a seed range separate from
validation.

## Runtime Agent

```python
from brandi_dog.agents.strategic_search_rl import StrategicSearchRLAgent

agent = StrategicSearchRLAgent(
    seed=1,
    weights_path="data/strategic_search_rl/run_1/ppo/checkpoints/actor_final.pt",
    device="cpu",
    encoder="v2",
)
```

Worst-case eight-pawn 7 states remain more expensive than ordinary decisions because
the unchanged engine explicitly generates thousands of legal allocations. The new
pipeline avoids repeated validation and duplicate neural encodings, but this engine
generation cost should be reported separately in speed-versus-quality experiments.
