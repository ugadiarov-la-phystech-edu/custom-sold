"""Batches of environments: reset and step take and return one entry per environment.

SingleEnv runs one environment in-process as a batch of one; VectorEnv runs each environment in its own process, so that
their steps run in parallel. Both expose num_envs, the single environment's observation_space, action_space and
max_episode_steps, and instruction_ids: each environment's episode instruction (num_envs, max_length) since its last
reset, or None for environments without one (sold.envs.wrappers.instruction). reset and step take optional indices: only
those environments are reset or stepped, and the results are theirs, in that order, so that each environment can end and
restart its episodes on its own.

step is step_async, which sends the actions, followed by step_wait, which gathers the results: between the two the
caller can do other work (train) while VectorEnv's workers step. One step can be in flight at a time; until it is
gathered, step_async, step and reset raise. SingleEnv steps in step_wait (in one process there is nothing to overlap).
"""

from collections.abc import Callable, Sequence
import gym
import multiprocessing
from multiprocessing.connection import Connection
import numpy as np
import operator
import random
import signal
import time
import torch
import traceback
from typing import Any

IN_FLIGHT = "A step is in flight: gather it with step_wait first."
NOTHING_IN_FLIGHT = "No step in flight: send one with step_async first."


class SingleEnv:
    """One environment as a batch of one; every other attribute (action_space, render, ...) is the environment's."""

    num_envs = 1

    def __init__(self, env: gym.Env) -> None:
        self.env = env
        self.instruction_ids: torch.Tensor | None = None
        self._pending_action: torch.Tensor | None = None  # The action of the step in flight.

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    @property
    def in_flight(self) -> bool:
        """Whether a step was sent with step_async and not yet gathered with step_wait."""
        return self._pending_action is not None

    def reset(self, indices: Sequence[int] | None = None) -> torch.Tensor:
        """The first observations, shape (1, ...); indices: None or [0]."""
        if self.in_flight:
            raise RuntimeError(IN_FLIGHT)
        check_indices(indices, self.num_envs)
        obs = self.env.reset().unsqueeze(0)
        self.instruction_ids = _batch_instruction_ids([_instruction_ids(self.env)])
        return obs

    def step(
        self, actions: torch.Tensor, indices: Sequence[int] | None = None
    ) -> tuple[torch.Tensor, list[float], list[bool], list[dict[str, Any]]]:
        """actions: (1, action_dim); indices: None or [0]. Returns the observations (1, ...) and lists of the rewards,
        dones and infos."""
        self.step_async(actions, indices)
        return self.step_wait()

    def step_async(self, actions: torch.Tensor, indices: Sequence[int] | None = None) -> None:
        """Keep the action (a copy) for step_wait, which steps the environment."""
        if self.in_flight:
            raise RuntimeError(IN_FLIGHT)
        check_indices(indices, self.num_envs)
        check_actions(actions, self.num_envs)
        self._pending_action = actions[0].detach().clone()

    def step_wait(self) -> tuple[torch.Tensor, list[float], list[bool], list[dict[str, Any]]]:
        """Step the environment with the action sent by step_async; the results as step's."""
        if self._pending_action is None:
            raise RuntimeError(NOTHING_IN_FLIGHT)
        action, self._pending_action = self._pending_action, None
        obs, reward, done, info = self.env.step(action)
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
    so they run in parallel, and while the trainer works between step_async and step_wait.
    A worker's error is raised in the trainer with the worker's traceback.
    """

    def __init__(self, env_factory: Callable[..., gym.Env], num_envs: int, seed: int = 0) -> None:
        context = multiprocessing.get_context("spawn")
        self.num_envs = num_envs
        self.connections: list[Connection] = []
        self.processes: list[Any] = []
        self.closed = False
        self.instruction_ids: torch.Tensor | None = None
        self._in_flight: list[int] | None = None  # The environments of the step in flight.
        self._unread: list[int] = []  # Workers whose reply to a request has not been read yet (close reads it).
        for index in range(num_envs):
            connection, child = context.Pipe()
            process = context.Process(
                target=env_worker, args=(child, env_factory, seed + 1000 * index), daemon=True, name=f"env-{index}"
            )
            process.start()
            child.close()
            self.connections.append(connection)
            self.processes.append(process)
            self._unread.append(index)  # Each worker first replies with its environment's spaces.
        self.observation_space, self.action_space, self.max_episode_steps = self._gather()[0]
        self.action_space.seed(seed)  # The trainer samples random actions from it.

    def _send(self, indices: Sequence[int], command: str, actions: np.ndarray | None = None) -> None:
        """Send command to the workers indices (with each one's row of actions); a failed send closes them all.

        Replies left unread by an interrupted gather (e.g. Ctrl-C while waiting) are read and dropped first, so that
        they are not taken for the replies to this command."""
        for index in list(self._unread):
            try:
                self.connections[index].recv()
            except (EOFError, OSError) as error:  # The worker has ended.
                self.close()
                raise RuntimeError(f"Environment worker {index} is gone.") from error
            self._unread.remove(index)
        for index in indices:
            try:
                self.connections[index].send((command, None if actions is None else actions[index]))
            except (BrokenPipeError, OSError) as error:  # The worker has ended; close reads the others' replies.
                self.close()
                raise RuntimeError(f"Environment worker {index} is gone.") from error
            self._unread.append(index)

    def _gather(self, indices: Sequence[int] | None = None) -> list[Any]:
        """The replies of the workers indices (all if None), in that order."""
        results = []
        for index in range(self.num_envs) if indices is None else indices:
            status, result = self.connections[index].recv()
            self._unread.remove(index)  # Not before: an interrupted recv leaves the reply to close.
            if status == "error":
                self.close()
                raise RuntimeError(f"Environment worker {index} failed:\n{result}")
            results.append(result)
        return results

    @property
    def in_flight(self) -> bool:
        """Whether a step was sent with step_async and not yet gathered with step_wait."""
        return self._in_flight is not None

    def reset(self, indices: Sequence[int] | None = None) -> torch.Tensor:
        """The first observations of the environments indices (all if None), (len(indices), ...)."""
        if self.in_flight:
            raise RuntimeError(IN_FLIGHT)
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
        self.step_async(actions, indices)
        return self.step_wait()

    def step_async(self, actions: torch.Tensor, indices: Sequence[int] | None = None) -> None:
        """Send the environments indices (all if None) their rows of actions (num_envs, action_dim) and return at
        once: the workers step while the caller goes on, until step_wait gathers the results."""
        if self.in_flight:
            raise RuntimeError(IN_FLIGHT)
        indices = check_indices(indices, self.num_envs)
        check_actions(actions, self.num_envs)  # Before sending: a request without its reply read desyncs the pipes.
        self._send(indices, "step", actions.detach().cpu().numpy())  # Pickled now: later changes to actions are not.
        self._in_flight = indices

    def step_wait(self) -> tuple[torch.Tensor, list[float], list[bool], list[dict[str, Any]]]:
        """Wait for the step sent by step_async; return the stepped environments' observations (len(indices), ...)
        and lists of their rewards, dones and infos, in the order of its indices."""
        if self._in_flight is None:
            raise RuntimeError(NOTHING_IN_FLIGHT)
        indices, self._in_flight = self._in_flight, None
        obs, rewards, dones, infos = zip(*self._gather(indices))
        return torch.from_numpy(np.stack(obs)), list(rewards), list(dones), list(infos)

    def close(self) -> None:
        """Close the environments and end the processes (terminating those that do not end within 10 s).

        Replies not read yet (of a step in flight, or left by an error or interruption while gathering) are read and
        dropped first, within 10 s in all: a worker blocked sending one (frames beyond the pipe's buffer) would never
        read the close."""
        if self.closed:
            return
        self.closed = True
        self._in_flight = None
        deadline = time.monotonic() + 10
        for index in self._unread:
            try:
                if self.connections[index].poll(max(0.0, deadline - time.monotonic())):
                    self.connections[index].recv()
            except (EOFError, OSError):  # The worker has already ended.
                pass
        self._unread = []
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
