"""Multi-armed bandits: epsilon-greedy, UCB1, Thompson sampling."""

from __future__ import annotations

import math
import random


class BanditRouter:
    def __init__(self, arms, policy="ucb1", epsilon=0.1, seed=42):
        if policy not in {"epsilon_greedy", "ucb1", "thompson"}:
            raise ValueError(f"unknown policy: {policy}")
        if not arms:
            raise ValueError("at least one arm is required")
        self.arms = [str(a) for a in arms]
        self.policy = policy
        self.epsilon = float(epsilon)
        self.rng = random.Random(seed)
        self.counts = {a: 0 for a in self.arms}
        self.rewards = {a: 0.0 for a in self.arms}
        self.total_pulls = 0
        self.total_reward = 0.0

    def _means(self):
        return {a: (self.rewards[a] / self.counts[a] if self.counts[a] else 0.0) for a in self.arms}

    def select(self):
        if self.policy == "epsilon_greedy":
            if self.rng.random() < self.epsilon:
                return self.rng.choice(self.arms)
            return max(self.arms, key=lambda a: self._means()[a])
        if self.policy == "thompson":
            best, best_sample = None, -1.0
            for arm in self.arms:
                successes = self.rewards[arm]
                failures = self.counts[arm] - successes
                sample = self.rng.betavariate(successes + 1, failures + 1)
                if sample > best_sample:
                    best, best_sample = arm, sample
            return best
        # UCB1
        for arm in self.arms:
            if self.counts[arm] == 0:
                return arm
        total = max(1, self.total_pulls)
        means = self._means()
        return max(
            self.arms, key=lambda a: means[a] + math.sqrt(2 * math.log(total) / self.counts[a])
        )

    def record(self, arm, reward):
        arm = str(arm)
        self.counts[arm] = self.counts.get(arm, 0) + 1
        self.rewards[arm] = self.rewards.get(arm, 0.0) + float(reward)
        self.total_pulls += 1
        self.total_reward += float(reward)

    def pull_and_record(self, reward_fn):
        arm = self.select()
        reward = reward_fn(arm)
        self.record(arm, reward)
        return arm, float(reward)

    def stats(self):
        return {
            "policy": self.policy,
            "total_pulls": self.total_pulls,
            "total_reward": round(self.total_reward, 6),
            "arms": {
                a: {"pulls": self.counts[a], "mean_reward": round(self._means()[a], 6)}
                for a in self.arms
            },
        }


def run_episode(router, reward_fn, steps=1000):
    for _ in range(steps):
        router.pull_and_record(reward_fn)
    return router.stats()
