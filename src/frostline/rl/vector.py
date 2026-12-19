"""Several ThrottleEnvs stepped together in one process, with automatic reset.

    venv = VectorThrottleEnv(8, scenario="random", seed=0)
    obs = venv.reset()                                  # (8, 23) float32
    obs, reward, terminated, truncated, info = venv.step(actions)   # actions (8,) ints

Autoreset happens in the SAME call that ends an episode: for an env whose episode
ended, ``obs[i]`` is already the first observation of its next episode, and the
observation the episode actually ended on is ``info["final_obs"][i]``. Use that
one for bootstrapping a truncated episode (time limit), never ``obs[i]``.
``info["episodes"]`` lists finished-episode summaries for logging.
"""
from __future__ import annotations

import numpy as np

from .throttle import ThrottleEnv


def env_seeds(seed: int, n: int) -> list[int]:
    """Independent 31-bit seeds for n environments, derived from one seed."""
    return [int(s.generate_state(1)[0] >> 1) for s in np.random.SeedSequence(seed).spawn(n)]


class VectorThrottleEnv:
    def __init__(self, num_envs: int, scenario="random", seed: int = 0, **kwargs):
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.num_envs = num_envs
        self.seeds = env_seeds(seed, num_envs)
        self.envs = [ThrottleEnv(scenario, s, **kwargs) for s in self.seeds]
        self.single_observation_space = self.envs[0].observation_space
        self.single_action_space = self.envs[0].action_space
        self._returns = np.zeros(num_envs)
        self._lengths = np.zeros(num_envs, np.int64)

    def reset(self) -> np.ndarray:
        self._returns[:] = 0.0
        self._lengths[:] = 0
        return np.stack([env.reset(seed=s)[0] for env, s in zip(self.envs, self.seeds)])

    def step(self, actions):
        actions = np.asarray(actions)
        if actions.shape != (self.num_envs,):
            raise ValueError(f"expected {self.num_envs} actions, got shape {actions.shape}")
        n = self.num_envs
        obs = np.empty((n,) + self.single_observation_space.shape, np.float32)
        final_obs = np.full_like(obs, np.nan)
        reward = np.empty(n)
        terminated = np.zeros(n, bool)
        truncated = np.zeros(n, bool)
        episodes = []
        for i, env in enumerate(self.envs):
            o, r, term, trunc, info = env.step(int(actions[i]))
            reward[i], terminated[i], truncated[i] = r, term, trunc
            self._returns[i] += r
            self._lengths[i] += 1
            if term or trunc:
                final_obs[i] = o
                episodes.append({"env": i, "return": float(self._returns[i]),
                                 "length": int(self._lengths[i]), "finished": bool(term),
                                 "seconds": info["tick"] / 60, "excursions": info["excursions"],
                                 "scenario": env._world.scenario.name})
                self._returns[i] = 0.0
                self._lengths[i] = 0
                o, _ = env.reset()              # streams run on: a fresh schedule each time
            obs[i] = o
        return obs, reward, terminated, truncated, {"final_obs": final_obs, "episodes": episodes}
