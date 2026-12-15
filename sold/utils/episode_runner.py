from collections import defaultdict, deque
from collections.abc import Callable, Sequence
import operator
from sold.envs.vector import check_indices
from sold.envs.wrappers.action_repeat import SIMULATOR_SUCCESSES
from sold.utils.profiling import Timings
import torch
from typing import Any

DEFAULT_SUCCESS_LAST_N = 5  # Simulator steps in the episodes' last_n_mean_success window (EpisodeSuccess).


class EpisodeRunner:
    """Steps a policy through a batch of environments (sold.envs.vector), one step or whole episodes at a time.

    Each environment ends its episodes on its own: step steps the environments with an episode in progress (done is
    False), and reset starts new episodes in some or all of them. The policy is called as policy(obs, is_first=...,
    mode=...) with the observations of all environments (static shapes) and returns their actions; is_first (num_envs,)
    marks the first step of each episode, and also every environment without an episode in progress, whose action is
    dropped. For environments with instructions (env.instruction_ids), the policy also gets instruction=..., each
    environment's episode instruction ids (num_envs, max_length). timings records env_reset, action_selection (with the
    actions' copy to the CPU) and env_step under the phase "collect" or "eval".

    A step can also be taken in two halves, so that the caller works while the environments step: begin_step chooses
    the actions and sends them (env.step_async), end_step gathers the results (env.step_wait); they are timed as
    env_send and env_wait instead of env_step. While a step is in flight, begin_step, step, reset and play_episodes
    raise; abandon_step drops it. self.action is set once the environments have taken the actions.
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
        self._in_flight: tuple[list[int], str] | None = None  # The stepped environments and phase of a begun step.

    @property
    def in_flight(self) -> bool:
        """Whether a step was begun (begin_step) and its results not yet gathered (end_step)."""
        return self._in_flight is not None

    def _check_idle(self) -> None:
        if self.in_flight:
            raise RuntimeError("A runner step is in flight: gather it with end_step first.")

    @property
    def all_done(self) -> bool:
        """No environment has an episode in progress."""
        return bool(self.done.all())

    def reset(self, indices: Sequence[int] | None = None, phase: str = "collect") -> torch.Tensor:
        """Start new episodes in the environments indices (all if None) and return their first observations,
        (len(indices), ...)."""
        self._check_idle()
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
        indices, action = self._choose_actions(mode, phase)
        every = len(indices) == self.env.num_envs
        with self.timings.measure(f"{phase}/env_step"):
            obs, rewards, dones, infos = self.env.step(action) if every else self.env.step(action, indices)
        self.action = action
        return self._take_results(indices, obs, rewards, dones, infos)

    def begin_step(self, mode: str, phase: str = "collect") -> list[int]:
        """The first half of step: choose the actions and send them (env.step_async), then return the indices of the
        stepped environments at once. Their environments step while the caller works, until end_step."""
        indices, action = self._choose_actions(mode, phase)
        with self.timings.measure(f"{phase}/env_send"):
            self.env.step_async(action, None if len(indices) == self.env.num_envs else indices)
        self.action, self._in_flight = action, (indices, phase)
        return indices

    def end_step(self) -> tuple[list[int], torch.Tensor, list[float], list[bool], list[dict[str, Any]]]:
        """The second half of step: wait for the results of the step begun by begin_step (timed as env_wait, under
        its phase) and return them as step does."""
        if self._in_flight is None:
            raise RuntimeError("No runner step in flight: begin one with begin_step first.")
        (indices, phase), self._in_flight = self._in_flight, None
        with self.timings.measure(f"{phase}/env_wait"):
            obs, rewards, dones, infos = self.env.step_wait()
        return self._take_results(indices, obs, rewards, dones, infos)

    def abandon_step(self) -> None:
        """Drop the step in flight, if any (after an error between begin_step and end_step): wait for its results
        (ignoring an error of the environments) and mark its environments' episodes ended, so that the runner can
        reset them."""
        if self._in_flight is None:
            return
        (indices, _), self._in_flight = self._in_flight, None
        self.done[indices] = True
        try:
            self.env.step_wait()
        except Exception:  # E.g. a worker's error: the environments are closed, and the caller's error goes on.
            pass

    @torch.no_grad()
    def _choose_actions(self, mode: str, phase: str) -> tuple[list[int], torch.Tensor]:
        """The environments with an episode in progress and the next actions, chosen by the policy (without
        gradients, also when the caller trains between begin_step and end_step)."""
        self._check_idle()
        indices = (~self.done).nonzero().flatten().tolist()
        if not indices:
            raise RuntimeError("No episode in progress: reset the environments first.")
        assert self.obs is not None  # Set by the reset that started the episodes.
        with self.timings.measure(f"{phase}/action_selection"):
            instruction = {} if self.instruction is None else {"instruction": self.instruction}
            action = self.policy(self.obs, is_first=self.is_first | self.done, mode=mode, **instruction).cpu()
        return indices, action

    def _take_results(
        self, indices: list[int], obs: torch.Tensor, rewards: list[float], dones: list[bool], infos: list[dict]
    ) -> tuple[list[int], torch.Tensor, list[float], list[bool], list[dict[str, Any]]]:
        """Record the stepped environments' observations and episode ends; return the step's results."""
        every = len(indices) == self.env.num_envs
        assert self.obs is not None  # Set by the reset that started the episodes (checked by _choose_actions).
        self.obs = obs if every else self._replace_rows(self.obs, indices, obs)
        self.done[indices], self.is_first[indices] = torch.tensor(dones, dtype=torch.bool), False
        return indices, obs, rewards, dones, infos

    @staticmethod
    def _replace_rows(batch: torch.Tensor, indices: list[int], rows: torch.Tensor) -> torch.Tensor:
        """A copy of batch with rows at indices: out of place, as callers may keep earlier observations (views)."""
        return batch.index_copy(0, torch.tensor(indices, device=batch.device), rows.to(batch.device))

    @torch.no_grad()
    def play_episodes(
        self,
        mode: str,
        num_episodes: int,
        render: Callable[[Any], torch.Tensor] | None = None,
        success_last_n: int = DEFAULT_SUCCESS_LAST_N,
    ) -> list[dict[str, Any]]:
        """Play num_episodes whole episodes without storing experience: every environment plays ceil(num_episodes /
        num_envs) episodes, each starting as soon as its previous one ends, and episode k of environment i is returned
        as episode i + k * num_envs if that is below num_episodes (the others are dropped). With episodes of equal
        length, the environments play in lockstep, as rounds of num_envs episodes.

        Each episode has the observations, rewards, "success_metrics" (EpisodeSuccess.metrics with a window of
        success_last_n simulator steps: none if its environment reports no "success" in its infos) and, with render
        (one environment only), a frame after every reset and step under "rendered".
        """
        EpisodeSuccess(success_last_n)  # Checks the window before any episode starts.
        self._check_idle()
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
        successes: dict[int, EpisodeSuccess] = {}
        episodes: dict[int, dict[str, Any]] = {}

        def start(indices: list[int]) -> None:
            for index, obs in zip(indices, self.reset(indices, phase="eval")):
                current[index] = defaultdict(list)
                successes[index] = EpisodeSuccess(success_last_n)
                self._record(current[index], obs, render)

        start(list(range(num_envs)))
        while not self.all_done:
            indices, obs, rewards, dones, infos = self.step(mode, phase="eval")
            restart = []
            for index, env_obs, reward, done, info in zip(indices, obs, rewards, dones, infos):
                episode = current[index]
                episode["reward"].append(reward)
                self._record(episode, env_obs, render)
                successes[index].add(info)
                if done:
                    episode["success_metrics"] = successes[index].metrics()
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

    def play_episode(
        self,
        mode: str = "eval",
        render: Callable[[Any], torch.Tensor] | None = None,
        success_last_n: int = DEFAULT_SUCCESS_LAST_N,
    ) -> dict[str, Any]:
        """One whole episode (of the first environment), as play_episodes."""
        return self.play_episodes(mode, 1, render, success_last_n)[0]


class EpisodeSuccess:
    """An episode's success, step by step (add each step's info): metrics() are its success at the last step, the
    fraction of its simulator steps that are successful (mean_success), that fraction over its last last_n simulator
    steps (all of them if it is shorter: last_n_mean_success) and whether any simulator step was successful
    (max_success).
    Simulator steps are those an info lists under SIMULATOR_SUCCESSES (ActionRepeat); an info without them is one
    simulator step, its own success. Steps and simulator steps that report no "success" (or None) count as
    unsuccessful; an episode none of whose steps reports one has no metrics, and one whose last step reports none has
    no last_step_success. One tracker per episode: start a new one at every reset."""

    def __init__(self, last_n: int) -> None:
        try:  # A whole number of steps (an int or numpy integer, not a bool), at least one.
            valid = not isinstance(last_n, bool) and operator.index(last_n) >= 1
        except TypeError:
            valid = False
        if not valid:
            raise ValueError(f"The last_n window needs a whole number of steps, at least one, got {last_n!r}.")
        self.num_steps = self.num_successes = 0  # Simulator steps.
        self.reported = False
        self.last: bool | None = None  # The last step's success, if it reported one.
        self.recent: deque[bool] = deque(maxlen=last_n)  # The last simulator steps' successes.

    def add(self, info: dict[str, Any]) -> None:
        value = info.get("success")
        self.last = None if value is None else bool(value)
        simulator = info.get(SIMULATOR_SUCCESSES, [value])
        self.reported |= any(success is not None for success in simulator)  # The last one is value.
        successes = [bool(success) for success in simulator]
        self.num_steps += len(successes)
        self.num_successes += sum(successes)
        self.recent.extend(successes)

    def metrics(self) -> dict[str, float]:
        if not self.reported:
            return {}
        metrics = {} if self.last is None else {"last_step_success": float(self.last)}
        return metrics | {
            "mean_success": self.num_successes / self.num_steps,
            "last_n_mean_success": sum(self.recent) / len(self.recent),
            "max_success": float(self.num_successes > 0),
        }


def average_success_metrics(episodes: Sequence[dict[str, float]]) -> dict[str, float]:
    """Each success metric (EpisodeSuccess.metrics) averaged over the episodes that have it."""
    values: defaultdict[str, list[float]] = defaultdict(list)
    for metrics in episodes:
        for key, value in metrics.items():
            values[key].append(value)
    return {key: sum(episode_values) / len(episode_values) for key, episode_values in values.items()}
