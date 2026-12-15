# ml-bandit-router

Multi-armed bandit library with epsilon-greedy, UCB1, and Thompson sampling policies for online routing. Written in Python for classical ML, feature engineering, and model evaluation, it runs locally and its test suite is fully testable offline.

## Problem

Online routing must explore while exploiting. This router tracks arm statistics and picks arms by configured policy — UCB1 bonuses, epsilon exploration, or Beta-posterior sampling.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Compare policies on Bernoulli arms:

```bash
ml-bandit-router --policy thompson --steps 1000 --json
```

3. Python API:

```bash
python3 -c "from ml_bandit_router import BanditRouter; b=BanditRouter(['a','b']); a=b.select(); b.record(a, 1.0); print(b.stats())"
```

## Architecture

State is counts and reward sums per arm. UCB1 adds `sqrt(2 ln t / n)` exploration bonuses (untried arms first); Thompson samples Beta(successes+1, failures+1) posteriors; epsilon-greedy explores uniformly with probability epsilon.

## Usage

```python
from ml_bandit_router import BanditRouter

bandit = BanditRouter(["a", "b"], policy="ucb1")
arm = bandit.select()
bandit.record(arm, 1.0)
```

CLI flags: `--policy {epsilon_greedy,ucb1,thompson}`, `--steps`, `--seed`, and `--json`.

## License

Apache-2.0. See [LICENSE](LICENSE).
