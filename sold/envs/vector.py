"""Batches of environments: reset and step take and return one entry per environment.

SingleEnv runs one environment in-process as a batch of one; VectorEnv runs each environment in its own process, so that
their steps run in parallel. Both expose num_envs, the single environment's observation_space, action_space and
max_episode_steps, and instruction_ids: each environment's episode instruction (num_envs, max_length) since its last
reset, or None for environments without one (sold.envs.wrappers.instruction). reset and step take optional indices: only
those environments are reset or stepped, and the results are theirs, in that order, so that each environment can end and
restart its episodes on its own.
"""

from collections.abc import Callable, Sequence
import gym
import multiprocessing
from multiprocessing.connection import Connection
import numpy as np
import operator
import random
import signal
import torch
import traceback
from typing import Any


class SingleEnv:
    """One environment as a batch of one; every other attribute (action_space, render, ...) is the environment's."""

    num_envs = 1

    def __init__(self, env: gym.Env) -> None:
        self.env = env
        self.instruction_ids: torch.Tensor | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self, indices: Sequence[int] | None = None) -> torch.Tensor:
        """The first observations, shape (1, ...); indices: None or [0]."""
        check_indices(indices, self.num_envs)
        obs = self.env.reset().unsqueeze(0)
        self.instruction_ids = _batch_instruction_ids([_instruction_ids(self.env)])
        return obs

    def step(
        self, actions: torch.Tensor, indices: Sequence[int] | None = None
    ) -> tuple[torch.Tensor, list[float], list[bool], list[dict[str, Any]]]:
        """actions: (1, action_dim); indices: None or [0]. Returns the observations (1, ...) and lists of the rewards,
        dones and infos."""
        check_indices(indices, self.num_envs)
        check_actions(actions, self.num_envs)
        obs, reward, done, info = self.env.step(actions[0])
        return obs.unsqueeze(0), [reward], [done], [info]


def check_indices(indices: Sequence[int] | None, num_envs: int) -> list[int]:
    """The environments indices selects (all if None); raises unless they are distinct integers in range(num_envs).
    Booleans are rejected: a mask such as the dones is not a list of indices."""
    if indices is None:
        return list(range(num_envs))
    indices = list(indices)
    if any(_is_bool(index) or not _is_integer(index) for index in indices):
        raise ValueError(f"Environment indices {indices} must be integers, not a mask.")
    indices = [operator.index(index) for index in indices]
    if not indices:
        raise ValueError("Select at least one environment.")
    if any(not 0 <= index < num_envs for index in indices):
        raise ValueError(f"Environment indices {indices} out of range for {num_envs} environments.")
    if len(set(indices)) < len(indices):
        raise ValueError(f"Environment indices {indices} repeat an environment.")
    return indices


def _is_bool(index: Any) -> bool:
    if isinstance(index, torch.Tensor):
        return index.dtype == torch.bool
    return isinstance(index, (bool, np.bool_))


def _is_integer(index: Any) -> bool:
    try:
        operator.index(index)
    except TypeError:
        return False
    return True


def check_actions(actions: torch.Tensor, num_envs: int) -> None:
    """Raise unless actions has one row per environment: step takes the rows of the environments it steps."""
    if actions.shape[0] != num_envs:
        raise ValueError(f"Expected actions for all {num_envs} environments, got {tuple(actions.shape)}.")


def _instruction_ids(env: gym.Env) -> np.ndarray | None:
    """The instruction ids of a reset environment, or None without an instruction."""
    return env.instruction_ids if hasattr(env, "instruction_ids") else None


def _batch_instruction_ids(ids: list[np.ndarray | None]) -> torch.Tensor | None:
    if all(env_ids is None for env_ids in ids):
        return None
    if any(env_ids is None for env_ids in ids) or len({env_ids.shape for env_ids in ids}) > 1:  # type: ignore[union-attr]
        shapes = [None if env_ids is None else env_ids.shape for env_ids in ids]
        raise ValueError(f"The environments' instructions differ in presence or length: {shapes}.")
    return torch.from_numpy(np.stack(ids))


def replace_instruction_ids(
    current: torch.Tensor | None, indices: list[int], num_envs: int, ids: list[np.ndarray | None]
) -> torch.Tensor | None:
    """The instruction ids (num_envs, max_length) after the environments indices reset with ids (all if indices are
    every environment), out of place. With instructions, the first reset must be of every environment."""
    batch = _batch_instruction_ids(ids)
    if indices == list(range(num_envs)):
        return batch
    if batch is None and current is None:
        return None
    if batch is None or (current is not None and current.shape[1:] != batch.shape[1:]):
        shapes = [
            None if current is None else tuple(current.shape[1:]),
            None if batch is None else tuple(batch.shape[1:]),
        ]
        raise ValueError(f"The environments' instructions differ in presence or length: {shapes}.")
    if current is None:  # The other environments would have no instruction.
        raise ValueError("Reset every environment before resetting some: the others have no instruction yet.")
    return current.index_copy(0, torch.tensor(indices), batch)


def env_worker(connection: Connection, env_factory: Callable[..., gym.Env], seed: int) -> None:
    """Build env_factory(seed=seed) and serve "reset", "step" and "close" requests until "close" or an error.

    Replies are ("ok", result) or ("error", traceback). Arrays travel as numpy arrays. The worker seeds Python's and
    numpy's generators with seed too (multi_object_fetch picks the number of distractors with random), and ignores
    Ctrl-C, which the trainer handles.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        random.seed(seed)
        np.random.seed(seed)
        env = env_factory(seed=seed)
        connection.send(("ok", (env.observation_space, env.action_space, env.max_episode_steps)))
        while True:
            command, data = connection.recv()
            if command == "reset":
                obs = env.reset().numpy()
                connection.send(("ok", (obs, _instruction_ids(env))))
            elif command == "step":
                obs, reward, done, info = env.step(torch.from_numpy(data))
                connection.send(("ok", (obs.numpy(), reward, done, info)))
            elif command == "close":
                env.close()
                connection.send(("ok", None))
                break
            else:
                raise ValueError(f"Unknown command: {command}")
    except Exception:
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


class VectorEnv:
    """num_envs environments, each built by env_factory(seed=seed + 1000 * index) in its own process.

    The processes are started with "spawn": fresh interpreters, each with its own rendering context and without the
    trainer's CUDA state. Steps are sent to the stepped environments (all by default) before their results are gathered,
    so they run in parallel.
    A worker's error is raised in the trainer with the worker's traceback.
    """

    def __init__(self, env_factory: Callable[..., gym.Env], num_envs: int, seed: int = 0) -> None:
        context = multiprocessing.get_context("spawn")
        self.num_envs = num_envs
        self.connections: list[Connection] = []
        self.processes: list[Any] = []
        self.closed = False
        self.instruction_ids: torch.Tensor | None = None
        for index in range(num_envs):
            connection, child = context.Pipe()
            process = context.Process(
                target=env_worker, args=(child, env_factory, seed + 1000 * index), daemon=True, name=f"env-{index}"
            )
            process.start()
            child.close()
            self.connections.append(connection)
            self.processes.append(process)
        self.observation_space, self.action_space, self.max_episode_steps = self._gather()[0]
        self.action_space.seed(seed)  # The trainer samples random actions from it.

    def _send(self, indices: Sequence[int], command: str, actions: np.ndarray | None = None) -> None:
        """Send command to the workers indices (with each one's row of actions); a failed send closes them all."""
        for index in indices:
            try:
                self.connections[index].send((command, None if actions is None else actions[index]))
            except (BrokenPipeError, OSError) as error:  # The worker has ended; earlier requests go unanswered.
                self.close()
                raise RuntimeError(f"Environment worker {index} is gone.") from error

    def _gather(self, indices: Sequence[int] | None = None) -> list[Any]:
        """The replies of the workers indices (all if None), in that order."""
        results = []
        for index in range(self.num_envs) if indices is None else indices:
            status, result = self.connections[index].recv()
            if status == "error":
                self.close()
                raise RuntimeError(f"Environment worker {index} failed:\n{result}")
            results.append(result)
        return results

    def reset(self, indices: Sequence[int] | None = None) -> torch.Tensor:
        """The first observations of the environments indices (all if None), (len(indices), ...)."""
        indices = check_indices(indices, self.num_envs)
        self._send(indices, "reset")
        obs, ids = zip(*self._gather(indices))
        self.instruction_ids = replace_instruction_ids(self.instruction_ids, indices, self.num_envs, list(ids))
        return torch.from_numpy(np.stack(obs))

    def step(
        self, actions: torch.Tensor, indices: Sequence[int] | None = None
    ) -> tuple[torch.Tensor, list[float], list[bool], list[dict[str, Any]]]:
        """actions: (num_envs, action_dim), of which only the rows of indices (all environments if None) are taken.
        Returns their observations (len(indices), ...) and lists of their rewards, dones and infos."""
        indices = check_indices(indices, self.num_envs)
        check_actions(actions, self.num_envs)  # Before sending: a request without its reply read desyncs the pipes.
        actions = actions.detach().cpu().numpy()
        self._send(indices, "step", actions)
        obs, rewards, dones, infos = zip(*self._gather(indices))
        return torch.from_numpy(np.stack(obs)), list(rewards), list(dones), list(infos)

    def close(self) -> None:
        """Close the environments and end the processes (terminating those that do not end within 10 s)."""
        if self.closed:
            return
        self.closed = True
        for connection in self.connections:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, OSError):  # The worker has already ended.
                pass
        for process in self.processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
        for connection in self.connections:
            connection.close()
