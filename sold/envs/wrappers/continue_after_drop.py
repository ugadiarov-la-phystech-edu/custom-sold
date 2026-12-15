import gym
import numpy as np


class ContinueAfterDrop(gym.Wrapper):
    """Keeps an episode running after a block falls off the table (info["dropped"], which ends multi_object_fetch's
    Stack episodes), at a constant reward from that simulator step until the reset. The episode then reaches the
    replay buffer, so the world model learns what a drop costs: the rest of the episode's reward. An unstable
    simulation (info["unstable"]) and gym's time limit still end the episode.

    Wraps the environment gym.make returns (gym's TimeLimit), inside ActionRepeat, so that it sees every simulator
    step."""

    def __init__(self, env: gym.Env, reward: float = 0.0) -> None:
        super().__init__(env)
        self.reward = reward
        self.dropped = False

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        obs, reward, done, info = self.env.step(action)
        self.dropped |= bool(info.get("dropped", False))
        if self.dropped:
            # gym's TimeLimit adds TimeLimit.truncated (False when the drop ended the episode too) once time is up.
            time_up = "TimeLimit.truncated" in info
            reward, done = self.reward, done and (bool(info.get("unstable", False)) or time_up)
        return obs, reward, done, info

    def reset(self, **kwargs) -> np.ndarray:
        self.dropped = False
        return self.env.reset(**kwargs)
