# Brändi Dog Online

Browser adaptation of Brändi Dog, a four-player team strategy game where cards move pawns and the card passed to a teammate can decide a round. Friends can play together online, with bots filling empty seats.

**[Play Brändi Dog at brandi-dog.app](https://brandi-dog.app)**

![A live Brändi Dog match showing the four-player board and the active player's hand](images/gameplay/board.webp)

## How to play

Two teams of two race to get all eight of their pawns into their safe zones. You sit across from your teammate, and each player starts with four pawns.

1. Choose **Create game**, take a seat, and share the game ID with friends. Or start on your own with bots in the other seats.
2. At the start of each hand, pick one card to exchange with your teammate. Their hand stays hidden, so use the board to judge what they might need.
3. On your turn, pick a card, choose its effect when prompted, select a pawn on the board, and press **Play**. An Ace or King can bring a pawn out of base. A 4 can move backward, a 7 can split its steps across pawns, and a Jack can swap two pawns on the track.

![Gameplay walkthrough showing the player selecting an entry card, choosing a pawn, and pressing Play](images/gameplay/first-move.gif)

See the [move preview screenshot](images/gameplay/move-preview.webp) for a still of the highlighted destination. The live game also has an interactive tutorial. See the [full game rules](rules.md) for movement, captures, and safe-zone entry.

## AI opponents and research

The bot research began as a master's thesis project. Brändi Dog makes a useful testbed because a bot has to coordinate with a partner, reason about hidden cards, and choose among many legal moves, especially when a 7 can split its steps across several pawns.

The lobby offers six bot settings spanning random legal play, hand-written strategy, neural move ranking, and Monte Carlo search. **Hard** samples possible hands and compares how its candidate moves play out over the rest of the round. **Very Hard** also accounts for the card it passed to its partner and uses a learned rollout policy by default. **Cheater** uses the actual dealt hands for its simulations, providing a full-information comparison.

The research code covers supervised imitation, PPO fine-tuning, and a separate experiment that distills a belief-based search teacher into a policy. The Python game engine enforces the rules for both human players and bots. The FastAPI backend manages online tables and sends updates to the TypeScript/Vite client.

## Project documentation

- [Agent guide](brandi_dog/agents/README.md) — the six lobby bots, how they pick moves and exchange cards, and the research agents.
- [Frontend](frontend/README.md) — the browser client, configuration, and assets.
- [Backend](backend/README.md) — online sessions, bot configuration, and optional decision logging.
- [PPO ranking](brandi_dog/agents/ppo_ranking/README.md) — fine-tuning and evaluating the supervised ranking policy.
- [Strategic Search RL](brandi_dog/agents/strategic_search_rl/README.md) — belief-based search, distillation, and PPO.
- [Thesis evaluation](presentation/REMOTE_EVALUATION.md) — reproducing seeded matchups and aggregating results.
