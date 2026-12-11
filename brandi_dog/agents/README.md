# Brändi Dog agents

The game engine generates legal actions and applies the chosen move. A bot supplies the decision policy for one seat, including which card to pass to its teammate and what to play on its turn. The [web bot factory](../../backend/app/bots.py) maps the lobby labels below to the Python implementations.

## Lobby bots

| Lobby setting | Card exchange | Play decisions |
| --- | --- | --- |
| **Idiot** · [RandomLegalAgent](random_legal_agent.py) | Chooses uniformly among legal exchanges using a seeded random generator. | Chooses uniformly among the engine's legal actions. This is the random baseline. |
| **Easy** · [HeuristicAgent](heuristic_agent.py) | Passes an entry card when it has a spare. With no entry card and all pawns in base, it sends a strong card to its partner. Otherwise it generally keeps the stronger cards. | Filters candidates, then prioritizes safe-zone progress, captures, entry from base, and track progress in that order. Within a priority it considers factors such as captures, deepest safe slot, and avoiding an extra lap. |
| **Medium** · [DeepLearningAgent](deep_learning_agent.py) | Uses the Easy exchange policy. | Encodes the active player's perspective and the candidate actions. The checkpoint scores the candidates in a single batch, and the bot plays the highest-scoring action. It uses the advanced heuristic's candidate generator, including its limit on large split-seven decisions. |
| **Hard** · [ImperfectInformationMonteCarloAgent](monte_carlo_imperfect.py) | Uses the balanced advanced heuristic exchange. | Ranks legal candidates by immediate position, then simulates the top three twice each with the balanced advanced heuristic. Each rollout samples the other players' hands while preserving hand sizes and the acting player's hand. The same hidden-hand sample is used across candidates for each rollout index. The bot chooses the highest mean team score. |
| **Very Hard** · [BeliefMonteCarloHeuristicAgent](belief_monte_carlo_heuristic_agent.py) | Protects its only entry card when it has no pawn on the track. It tries to give its partner an entry card when they have pawns in base, or a tactical card when they have pawns in play. | Uses the card it passed to its partner as a constraint on sampled hands while that card remains known in the current round. By default it simulates four candidates five times each using a learned imitation policy, then adds a small immediate strategic score to the mean rollout score. |
| **Cheater** · [MonteCarloAgent](monte_carlo_agent.py) | Searches exchanges using the engine's full state, including hidden hands and any recorded exchange choices. | Ranks candidates by immediate position and simulates the top three twice each from the actual dealt hands. The balanced advanced heuristic plays out each branch, and the bot picks the highest mean team score. |

The Monte Carlo bots search to the end of the current round, with a turn cap. Their evaluators reward team position, including progress toward the safe zones, and account for terminal wins and losses. See [position evaluation](action_evaluation.py), [strategic evaluation](strategic_evaluation.py), and [card sampling](card_beliefs.py) for the scoring and sampling details.

### Checkpoints and search settings

- **Medium** defaults to `reinforcement_learning/checkpoints/agent_0/checkpoint_agent_0_final.pt` under this directory. The backend requires a compatible checkpoint and accepts `BRANDI_MEDIUM_WEIGHTS` and `BRANDI_MEDIUM_DEVICE` overrides. Its encoder is inferred from the checkpoint's feature dimension.
- **Very Hard** defaults to the [Monte Carlo imitation checkpoint](../../data/datasets/monte_carlo_imitation/monte_carlo_model_learning_v2.pt) as its rollout policy. Set `BRANDI_MONTE_CARLO_IMITATION_WEIGHTS` and `BRANDI_MONTE_CARLO_IMITATION_DEVICE` to change the model or device. The backend accepts `BRANDI_VERY_HARD_TOP_K`, `BRANDI_VERY_HARD_ROLLOUTS`, `BRANDI_VERY_HARD_WORKERS`, and `BRANDI_VERY_HARD_ROLLOUT_POLICY` overrides.

## Research agents and training

- [Advanced heuristic](advanced_heuristic_agent.py) passes a spare entry card when it can and otherwise passes the lowest-valued card. During play it tries prioritized team objectives such as bringing a pawn into safety, entering from base, capturing, or advancing. It scores matching legal moves and supports balanced, aggressive, and defensive styles. The balanced policy also drives the default Hard and Cheater rollouts.
- [Supervised imitation](supervised_learning/dataset_builder.py) builds action-ranking examples from expert decisions. The V2 encoder represents the position and candidate action from the active player's perspective. `DeepLearningAgent` can load a compatible supervised or fine-tuned ranking checkpoint.
- [PPO ranking](ppo_ranking/README.md) fine-tunes the V2 ranking actor by training both teammates with one shared policy. A centralized critic can use hidden-card features during training. At inference the actor scores moves from the player's perspective and card exchange still uses a heuristic.
- [Strategic Search RL](strategic_search_rl/README.md) uses belief-based search to produce soft targets, distills those targets into a ranking actor, and fine-tunes it with PPO. Its runtime agent filters candidates and scores them in one batched pass.
- [Thesis evaluation](../../presentation/REMOTE_EVALUATION.md) documents how to reproduce matchups among the advanced heuristic, imperfect-information Monte Carlo, supervised ranking, and PPO ranking agents, including seeded games and aggregate statistics.
