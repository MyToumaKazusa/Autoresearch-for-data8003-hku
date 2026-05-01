"""Sampler configuration dataclass and NFE budget helpers."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import random

@dataclass
class SamplerConfig:
    """Sampler configuration object; fields only affect sampling, not training."""

    solver: str
    num_steps: int
    discretization: str
    schedule: str
    scaling: str
    stochastic: bool
    noise_scale: float

    def to_dict(self) -> dict:
        """Convert dataclass to dict for logging."""
        return asdict(self)

def estimate_nfe(config: SamplerConfig) -> int:
    """Estimate NFE from solver type for budget filtering."""
    if config.solver == "euler":
        return config.num_steps
    if config.solver == "heun":
        return max(1, config.num_steps * 2 - 1)
    return 10**9

def random_candidate(max_nfe: int) -> SamplerConfig:
    """Generate a random candidate that satisfies the NFE budget."""
    solvers = ["euler", "heun"]
    discretizations = ["edm", "edm", "edm", "iddpm", "vp", "ve"]
    schedules = ["linear", "linear", "linear", "vp", "ve"]
    scalings = ["none", "none", "none", "vp"]

    while True:
        solver = random.choice(solvers)
        if solver == "heun":
            max_steps = max(8, (max_nfe + 1) // 2)
        else:
            max_steps = max(8, max_nfe)
        num_steps = random.randint(8, max_steps)
        discretization = random.choice(discretizations)
        schedule = random.choice(schedules)
        scaling = random.choice(scalings)
        stochastic = random.choice([False, False, True])
        noise_scale = random.choice([0.0, 0.01, 0.02, 0.05])
        if not stochastic:
            noise_scale = 0.0

        candidate = SamplerConfig(
            solver=solver,
            num_steps=num_steps,
            discretization=discretization,
            schedule=schedule,
            scaling=scaling,
            stochastic=stochastic,
            noise_scale=noise_scale,
        )

        if estimate_nfe(candidate) <= max_nfe:
            return candidate
