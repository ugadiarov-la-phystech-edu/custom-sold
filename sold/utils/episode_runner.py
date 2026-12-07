from collections import defaultdict
from collections.abc import Callable, Sequence
from sold.envs.vector import check_indices
from sold.utils.profiling import Timings
import torch
from typing import Any


class EpisodeRunner:
    """Steps a policy through a batch of environments (sold.envs.vector), one step or whole episodes at a time.

    Each environment ends its episodes on its own: step steps the environments with an episode in progress (done is
    False), and reset starts new episodes in some or all of them. The policy is called as policy(obs, is_first=...,
    mode=...) with the observations of all environments (static shapes) and returns their actions; is_first (num_envs,)
    marks the first step of each episode, and also every environment without an episode in progress, whose action is
    dropped. For environments with instructions (env.instruction_ids), the policy also gets instruction=..., each
    environment's episode instruction ids (num_envs, max_length). timings records env_reset, action_selection (with the
    actions' copy to the CPU) and env_step under the phase "collect" or "eval".
    """

    def __init__(self, env: Any, policy: Callable[..., torch.Tensor], timings: Timings | None = None) -> None:
        self.env = env
        self.policy = policy
        self.timings = timings or Timings(enabled=False)
        num_envs = env.num_envs
        self.obs: torch.Tensor | None = None  # Each environment's last observation, (num_envs, ...).
        self.action: torch.Tensor | None = None  # The last actions chosen, (num_envs, action_dim) on the CPU.
        self.instruction: torch.Tensor | None = None  # Each episode's instruction ids, (num_envs, max_length).
        self.done = torch.ones(num_envs, dtype=torch.bool)  # No episode in progress.
        self.is_first = torch.ones(num_envs, dtype=torch.bool)  # The next step is the first of its episode.

    @property
    def all_done(self) -> bool:
        """No environment has an episode in progress."""
        return bool(self.done.all())

    def reset(self, indices: Sequence[int] | None = None, phase: str = "collect") -> torch.Tensor:
        """Start new episodes in the environments indices (all if None) and return their first observations,
        (len(indices), ...)."""
        num_envs = self.env.num_envs
        indices = check_indices(indices, num_envs)
        every = indices == list(range(num_envs))
        with self.timings.measure(f"{phase}/env_reset"):
            obs = self.env.reset() if every else self.env.reset(indices)
        if every:
            self.obs = obs
        else:
            if self.obs is None:  # The other environments have no observation yet.
                self.obs = obs.new_zeros((num_envs, *obs.shape[1:]))
            self.obs = self._replace_rows(self.obs, indices, obs)
        self.instruction = getattr(self.env, "instruction_ids", None)  # With the rows of the new episodes.
        self.done[indices], self.is_first[indices] = False, True
        return obs

    def step(
        self, mode: str, phase: str = "collect"
    ) -> tuple[list[int], torch.Tensor, list[float], list[bool], list[dict[str, Any]]]:
        """Take actions chosen in mode ("train", "eval" or "random") in the environments with an episode in progress;
        return their indices and their obs (len(indices), ...), rewards, dones and infos."""
        indices = (~self.done).nonzero().flatten().tolist()
        if not indices:
            raise RuntimeError("No episode in progress: reset the environments first.")
        assert self.obs is not None  # Set by the reset that started the episodes.
        every = len(indices) == self.env.num_envs
        with self.timings.measure(f"{phase}/action_selection"):
            instruction = {} if self.instruction is None else {"instruction": self.instruction}
            self.action = self.policy(self.obs, is_first=self.is_first | self.done, mode=mode, **instruction).cpu()
        with self.timings.measure(f"{phase}/env_step"):
            obs, rewards, dones, infos = self.env.step(self.action) if every else self.env.step(self.action, indices)
        self.obs = obs if every else self._replace_rows(self.obs, indices, obs)
        self.done[indices], self.is_first[indices] = torch.tensor(dones, dtype=torch.bool), False
        return indices, obs, rewards, dones, infos

    @staticmethod
    def _replace_rows(batch: torch.Tensor, indices: list[int], rows: torch.Tensor) -> torch.Tensor:
        """A copy of batch with rows at indices: out of place, as callers may keep earlier observations (views)."""
        return batch.index_copy(0, torch.tensor(indices, device=batch.device), rows.to(batch.device))

    @torch.no_grad()
    def play_episodes(
        self, mode: str, num_episodes: int, render: Callable[[Any], torch.Tensor] | None = None
    ) -> list[dict[str, Any]]:
        """Play num_episodes whole episodes without storing experience: every environment plays ceil(num_episodes /
        num_envs) episodes, each starting as soon as its previous one ends, and episode k of environment i is returned
        as episode i + k * num_envs if that is below num_episodes (the others are dropped). With episodes of equal
        length, the environments play in lockstep, as rounds of num_envs episodes.

        Each episode has the observations, rewards and, with render (one environment only), a frame after every reset
        and step under "rendered". Where its environment reports "success" in its infos, the episode also has the last
        step's "success" (if that step reports one) and "success_sum", the number of its steps whose info reports
        success (see success_fraction).
        """
        if not self.all_done:
            raise RuntimeError("Current training episode must have terminated before playing an episode.")
        num_envs = self.env.num_envs
        if render is not None and num_envs != 1:
            raise ValueError("Rendering needs a single environment.")

        if num_episodes == 0:
            return []
        rounds = -(-num_episodes // num_envs)  # Every environment plays as many, so that equal lengths stay in step.
        played = [0] * num_envs
        current: dict[int, defaultdict[str, Any]] = {}
        episodes: dict[int, dict[str, Any]] = {}

        def start(indices: list[int]) -> None:
            for index, obs in zip(indices, self.reset(indices, phase="eval")):
                current[index] = defaultdict(list)
                self._record(current[index], obs, render)

        start(list(range(num_envs)))
        while not self.all_done:
            indices, obs, rewards, dones, infos = self.step(mode, phase="eval")
            restart = []
            for index, env_obs, reward, done, info in zip(indices, obs, rewards, dones, infos):
                episode = current[index]
                episode["reward"].append(reward)
                self._record(episode, env_obs, render)
                if "success" in info:
                    episode["success_sum"] = episode.get("success_sum", 0) + int(bool(info["success"]))
                if done:
                    if "success" in info:
                        episode["success"] = bool(info["success"])
                    episodes[index + num_envs * played[index]] = episode
                    played[index] += 1
                    if played[index] < rounds:
                        restart.append(index)
            if restart:
                start(restart)
        return [episodes[index] for index in range(num_episodes)]

    def _record(
        self, episode: defaultdict[str, Any], obs: torch.Tensor, render: Callable[[Any], torch.Tensor] | None
    ) -> None:
        episode["obs"].append(obs.cpu())
        if render is not None:
            episode["rendered"].append(render(self.env))

    def play_episode(self, mode: str = "eval", render: Callable[[Any], torch.Tensor] | None = None) -> dict[str, Any]:
        """One whole episode (of the first environment), as play_episodes."""
        return self.play_episodes(mode, 1, render)[0]


def success_fraction(episode: dict[str, Any]) -> float:
    """The fraction of a played episode's steps (play_episodes) whose info reports success: its success_sum over its
    length, where steps that report none count as unsuccessful."""
    return episode.get("success_sum", 0) / len(episode["reward"])
