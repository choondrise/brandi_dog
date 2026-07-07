# Brandi Dog Online Backend

FastAPI wrapper around the existing `brandi_dog` engine. The backend does not modify core game rules; it keeps session state, seats, bots, and HTTP/WebSocket transport in `backend/app`.

## Run

```bash
cd backend
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cd ..
backend/.venv/bin/uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

API health check:

```bash
curl http://localhost:8000/api/health
```

## Bot Mapping

- `Idiot`: `RandomLegalAgent`
- `Easy`: `HeuristicAgent`
- `Medium`: `DeepLearningAgent` using the RL checkpoint under `brandi_dog/agents/reinforcement_learning/checkpoints/agent_0/checkpoint_agent_0_final.pt`
- `Hard`: `ImperfectInformationMonteCarloAgent`
- `Very Hard`: `BeliefMonteCarloHeuristicAgent` using the Monte Carlo imitation rollout checkpoint under `data/datasets/monte_carlo_imitation/monte_carlo_model_learning_v2.pt`
- `Cheater`: `MonteCarloAgent`

Sessions are in memory. Restarting the backend clears active games.

## Docker Deployment Notes

The backend Docker image must copy `data/` as well as `backend/` and `brandi_dog/`.
The `Very Hard` bot defaults to the tracked checkpoint at:

```text
/app/data/datasets/monte_carlo_imitation/monte_carlo_model_learning_v2.pt
```

Use these environment variables in Docker Compose for the current production bot defaults:

```bash
BRANDI_VERY_HARD_TOP_K=4
BRANDI_VERY_HARD_ROLLOUTS=5
BRANDI_VERY_HARD_WORKERS=2
BRANDI_VERY_HARD_ROLLOUT_POLICY=monte_carlo_imitation
BRANDI_MONTE_CARLO_IMITATION_DEVICE=cpu
BRANDI_MEDIUM_DEVICE=cpu
```

If human dataset collection is enabled in Docker, mount a host directory to
`/app/data/human_datasets` or another explicit dataset path. Do not write collected
datasets into the image filesystem.

## Human Dataset Collection

The backend can append human decisions as raw JSONL samples compatible with the existing supervised-learning encoders. Collection is disabled by default. When enabled, rows are written directly to disk and are not kept in RAM.

Environment variables:

```bash
BRANDI_COLLECT_HUMAN_DATASET=1
BRANDI_DATASET_DIR=/app/data/human_datasets
# optional explicit paths
BRANDI_TURN_DATASET_PATH=/app/data/human_datasets/human_turn_decisions.jsonl
BRANDI_SWAP_DATASET_PATH=/app/data/human_datasets/human_swap_decisions.jsonl
BRANDI_DATASET_CANDIDATE_ALTERNATIVES=10
```

Files:

- `human_turn_decisions.jsonl`: PLAY_LOOP decisions, using the same raw sample builder as the existing imitation/ranking dataset pipeline.
- `human_swap_decisions.jsonl`: TEAM_SWAPS decisions, same top-level JSONL shape in a separate file for a future swap model.

Status check:

```bash
curl http://localhost:8000/api/dataset/status
```

Encode turn samples later with:

```bash
python -m brandi_dog.agents.supervised_learning.encoders encode \
  --encoder v2 \
  --input /app/data/human_datasets/human_turn_decisions.jsonl \
  --output /app/data/human_datasets/human_turn_decisions_encoded_v2.jsonl

python -m brandi_dog.agents.supervised_learning.encoders to-pt \
  --input /app/data/human_datasets/human_turn_decisions_encoded_v2.jsonl \
  --output /app/data/human_datasets/human_turn_decisions_encoded_v2.pt
```
