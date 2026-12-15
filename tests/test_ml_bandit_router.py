import json

from ml_bandit_router import BanditRouter, run_episode
from ml_bandit_router.cli import main


def test_policies_converge_to_best_arm():
    import random

    for policy in ("ucb1", "thompson", "epsilon_greedy"):
        rng = random.Random(1)
        router = BanditRouter(["bad", "good"], policy=policy, seed=3)
        stats = run_episode(
            router,
            lambda arm, _rng=rng: 1.0 if _rng.random() < (0.9 if arm == "good" else 0.1) else 0.0,
            steps=400,
        )
        assert stats["arms"]["good"]["pulls"] > stats["arms"]["bad"]["pulls"]


def test_deterministic_seed():
    first = BanditRouter(["x", "y"], policy="thompson", seed=5)
    second = BanditRouter(["x", "y"], policy="thompson", seed=5)
    picks_first = []
    picks_second = []
    for _ in range(5):
        picks_first.append(first.select())
        first.record(picks_first[-1], 1)
        picks_second.append(second.select())
        second.record(picks_second[-1], 1)
    assert picks_first == picks_second


def test_cli(capsys):
    assert main(["--policy", "ucb1", "--steps", "200", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["arms"]["arm-c"]["pulls"] > payload["arms"]["arm-a"]["pulls"]
