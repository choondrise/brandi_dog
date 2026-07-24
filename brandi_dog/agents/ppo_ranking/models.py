from __future__ import annotations

from pathlib import Path

from brandi_dog.agents.supervised_learning.model import RankingScorer, torch


if torch is not None:
    from torch import nn


    class CentralValueNetwork(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, features):
            return self.net(features).squeeze(-1)
else:
    class CentralValueNetwork:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for PPO ranking training")


def load_actor(checkpoint_path: str, device):
    if torch is None:
        raise ImportError("PyTorch is required for PPO ranking training")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    feature_dim = int(checkpoint["action_dim"])
    hidden_dim = int(checkpoint.get("hidden_dim", 128))
    actor = RankingScorer(state_dim=0, action_dim=feature_dim, hidden_dim=hidden_dim).to(device)
    actor.load_state_dict(checkpoint["model_state"])
    return actor, feature_dim, hidden_dim, checkpoint


def save_actor_checkpoint(
    path: Path,
    actor,
    feature_dim: int,
    hidden_dim: int,
    games_completed: int,
    update_number: int,
    source_checkpoint: str,
) -> None:
    if torch is None:
        raise ImportError("PyTorch is required for PPO ranking training")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": {key: value.detach().cpu() for key, value in actor.state_dict().items()},
            "state_dim": 0,
            "action_dim": feature_dim,
            "hidden_dim": hidden_dim,
            "format": "ppo_finetuned_grouped_ranking_scorer",
            "encoder": "v2",
            "games_completed": games_completed,
            "ppo_update": update_number,
            "source_checkpoint": source_checkpoint,
        },
        path,
    )
