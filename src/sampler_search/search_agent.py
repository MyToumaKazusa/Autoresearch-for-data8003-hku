"""Search agent that proposes sampler configurations via portfolio + mutation."""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from .search_space import SamplerConfig, estimate_nfe, random_candidate

class SamplerSearchAgent:
    """Best-of-N sampler search with a high-upside candidate portfolio."""

    def __init__(
        self,
        max_nfe: int,
        warmup_trials: int = 6,
        significant_margin: float = 0.0,
        **_kwargs,
    ) -> None:
        self.max_nfe = max_nfe
        self.warmup_trials = warmup_trials
        self.significant_margin = significant_margin
        self.history: List[Dict] = []
        self._portfolio = self._build_portfolio()
        self._portfolio_cursor = 0

    def update(self, trial_record: Dict) -> None:
        self.history.append(trial_record)

    @staticmethod
    def _config(
        solver: str,
        num_steps: int,
        discretization: str = "edm",
        schedule: str = "linear",
        scaling: str = "none",
        stochastic: bool = False,
        noise_scale: float = 0.0,
    ) -> SamplerConfig:
        if not stochastic:
            noise_scale = 0.0
        return SamplerConfig(
            solver=solver,
            num_steps=num_steps,
            discretization=discretization,
            schedule=schedule,
            scaling=scaling,
            stochastic=stochastic,
            noise_scale=noise_scale,
        )

    def _build_portfolio(self) -> List[SamplerConfig]:
        if self.max_nfe >= 50:
            candidates = [
                self._config("heun", 24, stochastic=True, noise_scale=0.1),
                self._config("heun", 24, stochastic=True, noise_scale=0.08),
                self._config("heun", 24, stochastic=True, noise_scale=0.05),
                self._config("heun", 23, stochastic=True, noise_scale=0.05),
                self._config("heun", 25, stochastic=True, noise_scale=0.08),
                self._config("heun", 25, stochastic=True, noise_scale=0.05),
                self._config("heun", 22, stochastic=True, noise_scale=0.08),
                self._config("heun", 22, stochastic=True, noise_scale=0.05),
                self._config("heun", 24, stochastic=True, noise_scale=0.06),
                self._config("heun", 24, stochastic=True, noise_scale=0.04),
                self._config("heun", 23, stochastic=True, noise_scale=0.08),
                self._config("heun", 25, stochastic=True, noise_scale=0.06),
                self._config("heun", 24, stochastic=True, noise_scale=0.02),
            ]
        elif self.max_nfe >= 20:
            candidates = [
                self._config("heun", 10),
                self._config("heun", 10, stochastic=True, noise_scale=0.02),
                self._config("heun", 10, stochastic=True, noise_scale=0.05),
                self._config("heun", 9),
                self._config("heun", 9, stochastic=True, noise_scale=0.02),
                self._config("euler", 20),
                self._config("euler", 18),
                self._config("euler", 20, stochastic=True, noise_scale=0.02),
            ]
        else:
            candidates = []
        return [candidate for candidate in candidates if estimate_nfe(candidate) <= self.max_nfe]

    def _next_portfolio_candidate(self) -> Optional[SamplerConfig]:
        while self._portfolio_cursor < len(self._portfolio):
            candidate = self._portfolio[self._portfolio_cursor]
            self._portfolio_cursor += 1
            if estimate_nfe(candidate) <= self.max_nfe:
                return candidate
        return None

    def _best_config(self) -> Optional[SamplerConfig]:
        valid = [
            item
            for item in self.history
            if item.get("status") == "ok"
            and item.get("fid") is not None
            and not item.get("is_baseline_anchor", False)
        ]
        if not valid:
            valid = [
                item
                for item in self.history
                if item.get("status") == "ok" and item.get("fid") is not None
            ]
        if not valid:
            return None
        best_item = min(valid, key=lambda item: float(item["fid"]))
        return SamplerConfig(**best_item["sampler"])

    def _focused_candidate(self) -> SamplerConfig:
        if self.max_nfe >= 50:
            solver = "heun"
            num_steps = random.choice([22, 23, 24, 25])
            stochastic = True
            candidate = self._config(
                solver=solver,
                num_steps=num_steps,
                discretization="edm",
                schedule="linear",
                scaling="none",
                stochastic=stochastic,
                noise_scale=random.choice([0.04, 0.05, 0.06, 0.08, 0.1]),
            )
        elif self.max_nfe >= 20:
            solver = random.choice(["heun"] * 7 + ["euler"] * 3)
            num_steps = random.choice([8, 9, 10]) if solver == "heun" else random.choice([16, 18, 20])
            stochastic = random.random() < 0.3
            candidate = self._config(
                solver=solver,
                num_steps=num_steps,
                stochastic=stochastic,
                noise_scale=random.choice([0.01, 0.02, 0.05]) if stochastic else 0.0,
            )
        else:
            candidate = random_candidate(self.max_nfe)
        return candidate if estimate_nfe(candidate) <= self.max_nfe else random_candidate(self.max_nfe)

    def _mutate(self, config: SamplerConfig) -> SamplerConfig:
        solver = config.solver
        num_steps = config.num_steps
        discretization = config.discretization
        schedule = config.schedule
        scaling = config.scaling
        stochastic = config.stochastic
        noise_scale = config.noise_scale

        which = random.choice([
            "steps", "steps", "steps", "steps", "stochastic", "noise",
            "noise", "solver", "disc", "schedule", "scaling",
        ])

        if which == "steps":
            if solver == "heun" and self.max_nfe >= 50:
                num_steps = min(25, max(21, num_steps + random.choice([-2, -1, 1, 2])))
            elif solver == "heun":
                num_steps = min(max(1, (self.max_nfe + 1) // 2), max(6, num_steps + random.choice([-1, 1])))
            else:
                num_steps = min(self.max_nfe, max(8, num_steps + random.choice([-4, -2, 2, 4])))
        elif which == "solver":
            solver = "heun"
            num_steps = random.choice([22, 23, 24, 25]) if self.max_nfe >= 50 else random.choice([8, 9, 10])
        elif which == "disc":
            discretization = "edm"
        elif which == "schedule":
            schedule = "linear"
        elif which == "scaling":
            scaling = "none"
        elif which == "stochastic":
            stochastic = not stochastic
        elif which == "noise":
            stochastic = True
            noise_scale = random.choice([0.01, 0.02, 0.05, 0.08])

        candidate = self._config(
            solver=solver,
            num_steps=num_steps,
            discretization=discretization,
            schedule=schedule,
            scaling=scaling,
            stochastic=stochastic,
            noise_scale=noise_scale,
        )
        return candidate if estimate_nfe(candidate) <= self.max_nfe else self._focused_candidate()

    def propose(self) -> SamplerConfig:
        portfolio_candidate = self._next_portfolio_candidate()
        if portfolio_candidate is not None:
            return portfolio_candidate

        best = self._best_config()
        if best is None:
            return self._focused_candidate()

        if random.random() < 0.05:
            return self._focused_candidate()

        candidate = best
        for _ in range(random.choice([1, 1, 2])):
            candidate = self._mutate(candidate)
        return candidate
