# Running thesis evaluations on another machine

The experiment tasks are deterministic. A task is identified by its suite,
cell, and game index; its seed and seat rotation follow from that identity.
Every result directory also contains a manifest with hashes of the experiment
code, engine/agent code, and the two inference checkpoints used by the suites.

Do not merge aggregate CSV files by hand. Transfer the suite directory that
contains `manifest.json` and `games.jsonl`, merge those raw results, and
regenerate summaries afterward.

## Prepare the worker

Use the same Git commit on both machines:

```bash
git clone <repository-url> MastersThesis
cd MastersThesis
git checkout <commit-sha>
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r presentation/requirements-evaluation.txt
python -m pip install --no-deps -e .
python -m presentation.thesis_experiments doctor --runtime-only
```

The requirements file pins the numerical runtime used by the experiment
workers. The editable install then exposes `brandi_dog` and
`presentation.thesis_experiments` without asking pip to resolve a second,
potentially different set of dependencies.

The public evaluation runtime requires the final PPO actor and supervised
ranking model. Raw experiment results, notebooks, thesis text, generated
figures, and LaTeX build files remain ignored.

Before a long run, execute a smoke test in a separate output directory:

```bash
python -m presentation.thesis_experiments run \
  --suite mc-rollout-policy \
  --smoke \
  --workers 2 \
  --output-root /tmp/brandi-thesis-smoke
```

## Complete the paired PPO ablation

The rework PPO ablation contains two 2,000-game cells with identical seeds,
side assignments, and seat rotations. If the output directory already contains
the completed legacy `ranking_vs_heuristic` cell, upgrade its manifest once:

```bash
OUTPUT_ROOT=presentation/data/experiments-rework

python -m presentation.thesis_experiments prepare-ppo-ablation \
  --output-root "$OUTPUT_ROOT"

python -m presentation.thesis_experiments status \
  --suite ppo-ablation \
  --output-root "$OUTPUT_ROOT"
```

The preparation command validates the legacy manifest, engine/agent and model
hashes, task IDs, seeds, sides, and seat rotations before preserving the old
manifest as `manifest.before-paired-ablation.json`. Expected status after the
migration is `completed=2000/4000`, `pending=2000`, and `errors=0`. Do not
continue if those counts differ.

Run or resume only the missing PPO cell with:

```bash
python -m presentation.thesis_experiments run \
  --suite ppo-ablation \
  --workers 4 \
  --output-root "$OUTPUT_ROOT"
```

After status reaches `completed=4000/4000`, generate the paired bootstrap,
exact McNemar test, secondary metric differences, and figure:

```bash
python -m pip install -r presentation/requirements-analysis.txt

python -m presentation.thesis_experiments aggregate \
  --suite ppo-ablation \
  --output-root "$OUTPUT_ROOT"
```

The paired outputs are `paired_ablation.csv`, `paired_outcomes.csv`, and
`paired_secondary_metrics.csv` under the suite directory. If this is run on a
different machine, transfer the existing legacy `ppo-ablation` directory to
that machine before preparation; otherwise a fresh run correctly schedules all
4,000 games.

## Recommended: assign whole suites

Whole-suite assignment avoids overlapping tasks and is the simplest workflow.
For example, machine A can run `mixed-teams` while machine B runs:

```bash
python -m presentation.thesis_experiments run \
  --suite mc-rollout-policy \
  --workers 4
```

The run is resumable with the same command. Monitor it with:

```bash
python -m presentation.thesis_experiments status \
  --suite mc-rollout-policy
```

## Optional: split one suite between two machines

Both machines must use the same commit, dependency versions, shard count, and
model checkpoints. Shard indexes are zero-based and must not overlap. Tasks are
distributed in four-game blocks so every shard preserves the A/B side rotation
inside each experiment cell.

Machine A:

```bash
python -m presentation.thesis_experiments run \
  --suite mixed-teams \
  --workers 4 \
  --shard-count 2 \
  --shard-index 0
```

Machine B:

```bash
python -m presentation.thesis_experiments run \
  --suite mixed-teams \
  --workers 4 \
  --shard-count 2 \
  --shard-index 1
```

Do not shard `mc-latency`. It is intentionally restricted to one worker on one
machine so CPU contention and hardware differences do not invalidate timings.

## Transfer and merge

On the worker, create an archive after the suite or shard finishes:

```bash
tar -czf /tmp/mc-rollout-policy-results.tar.gz \
  -C presentation/data/experiments \
  mc-rollout-policy
```

Transfer that archive by `scp`, a private drive, or another non-public channel.
On the primary machine:

```bash
mkdir -p /tmp/brandi-remote-results
tar -xzf /path/to/mc-rollout-policy-results.tar.gz \
  -C /tmp/brandi-remote-results
python -m presentation.thesis_experiments merge \
  --suite mc-rollout-policy \
  --source-root /tmp/brandi-remote-results
python -m presentation.thesis_experiments status \
  --suite mc-rollout-policy
```

The merge rejects a different manifest, unknown task IDs, and conflicting
duplicates. Identical duplicates are skipped. Stop local writers for that suite
before merging.

After all shards have been merged and status reports 100 percent:

```bash
python -m presentation.thesis_experiments aggregate \
  --suite mc-rollout-policy
```

Do not commit raw result archives or `presentation/data/`. If Git must be used
for transport, use a private temporary repository rather than forcing ignored
files into the public project history.
