# Brandi Dog Online Backend

FastAPI service around the `brandi_dog` rules engine. It owns online session state, seats, bot turns, and action validation. The [browser client](../frontend/README.md) submits moves over HTTP and receives session updates over WebSocket.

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

## Sessions and bots

Sessions are in memory. Restarting the backend clears active games.

The [agent guide](../brandi_dog/agents/README.md) lists the lobby bot implementations, their behavior, and checkpoint requirements. If you enable Medium, provide the default checkpoint or set `BRANDI_MEDIUM_WEIGHTS` to a compatible one.

## Docker Deployment Notes

The backend Docker image must copy `data/` as well as `backend/` and `brandi_dog/`.
The `Very Hard` bot defaults to the tracked checkpoint at:

```text
/app/data/datasets/monte_carlo_imitation/monte_carlo_model_learning_v2.pt
```

Set these environment variables when configuring the container. This example uses the default search settings and selects CPU inference.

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
