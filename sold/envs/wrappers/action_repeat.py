import gym
import numpy as np

# The info key of each simulator step's success (None where it reported none), in order, when the environment reports
# success: info["success"] is the last one's. EpisodeSuccess counts them for mean_success, last_n_mean_success and
# max_success.
SIMULATOR_SUCCESSES = "simulator_successes"


class ActionRepeat(gym.Wrapper):
    def __init__(self, env: gym.Env, action_repeat: int = 1) -> None:
        super().__init__(env)
        self.action_repeat = action_repeat

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        accumulated_reward = 0.0
        successes = []
        for _ in range(self.action_repeat):
            obs, reward, done, info = self.env.step(action)
            accumulated_reward += reward
            successes.append(info.get("success"))
            if done:
                break
        if any(success is not None for success in successes):
            info = {**info, SIMULATOR_SUCCESSES: successes}
        return obs, accumulated_reward, done, info
