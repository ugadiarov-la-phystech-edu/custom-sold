"""envs/vector.py: batches of environments."""

import functools
import multiprocessing
import numpy as np
import pytest
import random
import signal
from sold.envs.vector import SingleEnv, VectorEnv, check_indices, env_worker
from tests import fakes
import time
import torch


def test_single_env_is_a_batch_of_one():
    env = fakes.make_fake_env()
    single = SingleEnv(env)
    assert single.num_envs == 1 and single.action_space is env.action_space and single.max_episode_steps == 8
    assert single.observation_space is env.observation_space  # The frame size SOLDModule checks.
    assert single.reset().shape == (1, 3, 16, 16)
    obs, rewards, dones, infos = single.step(torch.zeros(1, 2))
    assert obs.shape == (1, 3, 16, 16) and isinstance(rewards[0], float) and dones == [False] and "success" in infos[0]
    assert single.render(size=(4, 4)).shape == (4, 4, 3)  # Other attributes are the environment's.
    single.close()
    assert env.unwrapped.closed


def test_vector_env_steps_each_environment_in_its_own_process():
    env = VectorEnv(functools.partial(fakes.make_seeded_fake_env, max_episode_steps=4), num_envs=2, seed=3)
    try:
        assert env.num_envs == 2 and env.max_episode_steps == 4 and env.action_space.shape == (2,)
        assert env.observation_space.shape == (3, 16, 16)  # A single environment's frames.
        assert len({process.pid for process in env.processes}) == 2
        obs = env.reset()
        assert obs.shape == (2, 3, 16, 16) and obs.dtype == torch.uint8
        assert [obs[index, 1].max().item() for index in range(2)] == [3, 1003 % 256]  # Seeds seed + 1000 * index.
        for _ in range(4):
            obs, rewards, dones, infos = env.step(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
        assert dones == [True, True] and len(rewards) == 2 and "success" in infos[1]
        assert not torch.equal(obs[0, 0], obs[1, 0])  # Each environment took its own action.
    finally:
        env.close()
    assert not any(process.is_alive() for process in env.processes)
    env.close()  # Closing again does nothing.


def test_single_env_resets_and_steps_its_one_environment_by_index():
    single = SingleEnv(fakes.make_fake_env())
    assert single.reset([0]).shape == (1, 3, 16, 16)
    obs, rewards, dones, infos = single.step(torch.zeros(1, 2), [0])
    assert obs.shape == (1, 3, 16, 16) and len(rewards) == len(dones) == len(infos) == 1


@pytest.mark.parametrize(
    "indices, match", [([], "at least one"), ([1], "out of range"), ([0, 0], "repeat an environment")]
)
def test_single_env_rejects_bad_indices(indices, match):
    single = SingleEnv(fakes.make_fake_env())
    with pytest.raises(ValueError, match=match):
        single.reset(indices)
    single.reset()
    with pytest.raises(ValueError, match=match):
        single.step(torch.zeros(1, 2), indices)


@pytest.fixture
def vector_env():
    env = VectorEnv(functools.partial(fakes.make_seeded_fake_env, max_episode_steps=4), num_envs=3, seed=3)
    yield env
    env.close()


def _markers(obs):
    return [image[1].max().item() for image in obs]  # The green channel tells the workers apart.


def _time(obs):
    return [image[2].max().item() // 20 for image in obs]  # The blue channel shows each environment's step.


def test_vector_env_resets_only_the_given_environments(vector_env):
    vector_env.reset()
    actions = torch.zeros(3, 2)
    for _ in range(2):
        vector_env.step(actions)
    obs = vector_env.reset([2, 0])
    assert obs.shape == (2, 3, 16, 16) and _markers(obs) == [2003 % 256, 3]  # In the order of the indices.
    obs, _, _, _ = vector_env.step(actions)
    assert _time(obs) == [1, 3, 1]  # Environment 1 kept its episode.


def test_vector_env_steps_only_the_given_environments(vector_env):
    vector_env.reset()
    actions = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    obs, rewards, dones, infos = vector_env.step(actions, [1])
    assert obs.shape == (1, 3, 16, 16) and _markers(obs) == [1003 % 256] and _time(obs) == [1]
    assert len(rewards) == len(dones) == len(infos) == 1
    obs, _, _, _ = vector_env.step(actions, [2, 1])
    assert _markers(obs) == [2003 % 256, 1003 % 256] and _time(obs) == [1, 2]
    obs, _, _, _ = vector_env.step(actions)  # All of them, each at its own step.
    assert _time(obs) == [1, 3, 2]


def test_vector_env_steps_each_environment_with_its_own_row_of_actions(vector_env):
    vector_env.reset()
    first, _, _, _ = vector_env.step(torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]]), [2])
    vector_env.reset([2])
    second, _, _, _ = vector_env.step(torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]))
    assert torch.equal(first[0], second[2])  # Environment 2 took row 2 both times.


def test_vector_env_with_all_indices_is_the_whole_batch(vector_env):
    reset_all = vector_env.reset()
    assert torch.equal(vector_env.reset([0, 1, 2]), reset_all)
    actions = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    by_index = vector_env.step(actions, [0, 1, 2])
    vector_env.reset()
    whole = vector_env.step(actions)
    assert torch.equal(by_index[0], whole[0]) and by_index[1:] == whole[1:]


@pytest.mark.parametrize("indices, match", [([], "at least one"), ([3], "out of range"), ([-1], "out of range")])
def test_vector_env_rejects_bad_indices(vector_env, indices, match):
    with pytest.raises(ValueError, match=match):
        vector_env.reset(indices)
    vector_env.reset()
    with pytest.raises(ValueError, match=match):
        vector_env.step(torch.zeros(3, 2), indices)
    assert vector_env.step(torch.zeros(3, 2))[0].shape[0] == 3  # Nothing was sent: the workers still answer in turn.


def test_vector_env_raises_the_error_of_a_stepped_worker():
    env = VectorEnv(fakes.make_env_failing_from_seed_1000, num_envs=2)
    try:
        env.reset()
        env.step(torch.zeros(2, 2), [0])
        with pytest.raises(RuntimeError, match="(?s)Environment worker 1 failed.*step failed"):
            env.step(torch.zeros(2, 2), [1])
        assert env.closed
    finally:
        env.close()


def test_single_env_gives_the_episodes_instruction():
    single = SingleEnv(fakes.make_fake_env(instruction={"max_length": 4}))
    assert single.instruction_ids is None  # Known only after a reset.
    single.reset()
    assert single.instruction_ids.tolist() == [[352, 646, 0, 0]] and single.instruction_ids.dtype == torch.int64
    single.step(torch.zeros(1, 2))
    assert single.instruction_ids.tolist() == [[352, 646, 0, 0]]
    single.reset()
    assert single.instruction_ids.tolist() == [[352, 12, 8, 269]]


def test_environments_without_instructions_give_none():
    single = SingleEnv(fakes.make_fake_env())
    single.reset()
    assert single.instruction_ids is None
    env = VectorEnv(functools.partial(fakes.make_fake_env, max_episode_steps=4), num_envs=1)
    try:
        env.reset()
        assert env.instruction_ids is None
    finally:
        env.close()


def test_vector_env_gathers_the_instructions_of_its_workers():
    factory = functools.partial(fakes.make_fake_env, max_episode_steps=4, instruction={"max_length": 4})
    env = VectorEnv(factory, num_envs=2, seed=0)
    try:
        assert env.instruction_ids is None
        env.reset()  # Workers' seeds 0 and 1000 start at different instructions.
        assert env.instruction_ids.tolist() == [[352, 646, 0, 0], [352, 12, 8, 269]]
        assert env.instruction_ids.dtype == torch.int64
        env.step(torch.zeros(2, 2))
        assert env.instruction_ids.tolist() == [[352, 646, 0, 0], [352, 12, 8, 269]]
        env.reset()
        assert env.instruction_ids.tolist() == [[352, 12, 8, 269], [352, 646, 0, 0]]
    finally:
        env.close()


@pytest.mark.parametrize(
    "indices",
    [[True, False], np.array([True, False]), torch.tensor([True, False]), [0.5], torch.tensor([0.0]), ["0"]],
    ids=["bools", "numpy_mask", "torch_mask", "float", "float_tensor", "string"],
)
def test_indices_must_be_integers(indices):
    with pytest.raises(ValueError, match="must be integers, not a mask"):
        check_indices(indices, 2)


def test_indices_may_be_integer_arrays_and_tensors():
    assert check_indices(np.array([1, 0]), 2) == [1, 0] and check_indices(torch.tensor([1]), 2) == [1]
    assert check_indices([np.int64(0)], 2) == [0] and all(
        type(index) is int for index in check_indices(np.arange(2), 2)
    )


@pytest.mark.parametrize("make", [lambda: SingleEnv(fakes.make_fake_env()), lambda: fakes.FakeBatchEnv(1)])
def test_steps_take_one_row_of_actions_per_environment(make):
    env = make()
    env.reset()
    with pytest.raises(ValueError, match="actions for all 1 environments, got \\(2, 2\\)"):
        env.step(torch.zeros(2, 2), [0])


def test_vector_env_checks_the_actions_before_sending_any(vector_env):
    vector_env.reset()
    with pytest.raises(ValueError, match="actions for all 3 environments"):
        vector_env.step(torch.zeros(2, 2), [0, 2])
    obs, _, _, _ = vector_env.step(torch.zeros(3, 2))  # No reply was left unread.
    assert _time(obs) == [1, 1, 1]


def test_vector_env_closes_when_a_worker_is_gone(vector_env):
    vector_env.reset()
    vector_env.connections[1].close()  # As if the pipe to worker 1 broke.
    with pytest.raises(RuntimeError, match="Environment worker 1 is gone"):
        vector_env.step(torch.zeros(3, 2), [0, 1])
    assert vector_env.closed


# ------------------------------------------------------------------ steps sent without waiting (step_async, step_wait)
@pytest.mark.parametrize("indices", [None, [2, 0]], ids=["all", "some"])
def test_vector_env_step_async_then_step_wait_is_a_step(vector_env, indices):
    actions = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    vector_env.reset()
    assert not vector_env.in_flight
    assert vector_env.step_async(actions, indices) is None
    assert vector_env.in_flight
    split = vector_env.step_wait()
    assert not vector_env.in_flight
    vector_env.reset()
    whole = vector_env.step(actions, indices)
    assert torch.equal(split[0], whole[0]) and split[1:] == whole[1:]
    assert _markers(split[0]) == ([3, 1003 % 256, 2003 % 256] if indices is None else [2003 % 256, 3])


def test_vector_env_step_async_returns_before_the_workers_have_stepped():
    gate = multiprocessing.get_context("spawn").Event()
    env = VectorEnv(functools.partial(fakes.make_gated_fake_env, gate=gate, max_episode_steps=4), num_envs=2, seed=3)
    try:
        env.reset()
        env.step_async(torch.zeros(2, 2))
        assert not any(connection.poll(0.2) for connection in env.connections)  # Both workers wait at the gate.
        gate.set()
        obs, rewards, dones, infos = env.step_wait()
        assert _time(obs) == [1, 1] and dones == [False, False] and len(rewards) == len(infos) == 2
    finally:
        gate.set()
        env.close()


def test_vector_env_takes_the_actions_as_they_were_when_sent(vector_env):
    vector_env.reset()
    actions = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    vector_env.step_async(actions)
    sent = actions.clone()
    actions.zero_()  # The caller may reuse its tensor (CUDA-graph outputs are overwritten) while the step runs.
    split = vector_env.step_wait()
    vector_env.reset()
    assert torch.equal(split[0], vector_env.step(sent)[0])


def test_vector_env_allows_one_step_in_flight(vector_env):
    vector_env.reset()
    actions = torch.zeros(3, 2)
    vector_env.step_async(actions, [1])
    for request in (
        lambda: vector_env.step_async(actions),
        lambda: vector_env.step(actions),
        lambda: vector_env.reset(),
        lambda: vector_env.reset([0]),
    ):
        with pytest.raises(RuntimeError, match="A step is in flight"):
            request()
    obs, _, _, _ = vector_env.step_wait()  # The refused requests sent nothing: the pending step is intact.
    assert _markers(obs) == [1003 % 256] and _time(obs) == [1]
    with pytest.raises(RuntimeError, match="No step in flight"):
        vector_env.step_wait()
    assert _time(vector_env.step(actions)[0]) == [1, 2, 1]  # Each worker answers in turn.


@pytest.mark.parametrize(
    "actions, indices, error, match",
    [
        (torch.zeros(2, 2), [0, 2], ValueError, "actions for all 3 environments"),
        (torch.zeros(3, 2), [3], ValueError, "out of range"),
        (torch.zeros(3, 2), [True, False, True], ValueError, "not a mask"),
    ],
)
def test_vector_env_step_async_checks_before_sending_anything(vector_env, actions, indices, error, match):
    vector_env.reset()
    with pytest.raises(error, match=match):
        vector_env.step_async(actions, indices)
    assert not vector_env.in_flight
    with pytest.raises(RuntimeError, match="No step in flight"):
        vector_env.step_wait()
    assert _time(vector_env.step(torch.zeros(3, 2))[0]) == [1, 1, 1]


def test_vector_env_raises_a_workers_error_when_its_step_is_gathered():
    env = VectorEnv(fakes.make_env_failing_from_seed_1000, num_envs=2)
    try:
        env.reset()
        env.step_async(torch.zeros(2, 2))  # Worker 1 fails, but only its reply tells.
        with pytest.raises(RuntimeError, match="(?s)Environment worker 1 failed.*step failed"):
            env.step_wait()
        assert env.closed and not env.in_flight
    finally:
        env.close()


def test_vector_env_closes_with_a_step_in_flight(vector_env):
    vector_env.reset()
    vector_env.step_async(torch.zeros(3, 2))
    vector_env.close()  # The workers answer the step, then the close.
    assert vector_env.closed and not vector_env.in_flight
    assert not any(process.is_alive() for process in vector_env.processes)
    with pytest.raises(RuntimeError, match="No step in flight"):
        vector_env.step_wait()


def test_vector_env_closes_when_a_worker_is_gone_while_sending_a_step(vector_env):
    vector_env.reset()
    vector_env.connections[2].close()
    with pytest.raises(RuntimeError, match="Environment worker 2 is gone"):
        vector_env.step_async(torch.zeros(3, 2))
    assert vector_env.closed and not vector_env.in_flight


def test_vector_env_drops_the_replies_an_interrupted_wait_left_unread(vector_env):
    """As after Ctrl-C while step_wait waited: the replies still in the pipes are not taken for the next request's."""
    vector_env.reset()
    vector_env.step_async(torch.zeros(3, 2))
    vector_env._in_flight = None  # step_wait cleared it, and was interrupted before reading the replies.
    obs = vector_env.reset([1, 2])
    assert _markers(obs) == [1003 % 256, 2003 % 256] and _time(obs) == [0, 0]
    assert _time(vector_env.step(torch.zeros(3, 2))[0]) == [2, 1, 1]  # Environment 0 kept its stepped episode.


def test_vector_env_closes_when_a_worker_ends_before_its_unread_reply(vector_env):
    vector_env.reset()
    vector_env.step_async(torch.zeros(3, 2))
    vector_env._in_flight = None
    vector_env.connections[1].recv()  # Read, then the pipe breaks, as if the worker ended.
    vector_env.connections[1].close()
    with pytest.raises(RuntimeError, match="Environment worker 1 is gone"):
        vector_env.reset()
    assert vector_env.closed


def _stepped(env):
    """How many steps each environment of a SingleEnv or FakeBatchEnv has taken in its episode."""
    envs = env.envs if hasattr(env, "envs") else [env.env]
    return [inner.unwrapped.t for inner in envs]


@pytest.mark.parametrize(
    "make, indices",
    [
        (lambda: SingleEnv(fakes.make_fake_env()), None),
        (lambda: SingleEnv(fakes.make_fake_env()), [0]),
        (lambda: fakes.FakeBatchEnv(3), None),
        (lambda: fakes.FakeBatchEnv(3), [2, 0]),
    ],
    ids=["single", "single_by_index", "batch", "batch_some"],
)
def test_in_process_batches_step_when_the_step_is_gathered(make, indices):
    """SingleEnv and FakeBatchEnv keep VectorEnv's contract; they step in step_wait (no overlap in one process)."""
    env, reference = make(), make()
    env.reset()
    reference.reset()
    actions = torch.linspace(-1, 1, 2 * env.num_envs).reshape(env.num_envs, 2)
    sent = actions.clone()
    env.step_async(actions, indices)
    assert env.in_flight and _stepped(env) == [0] * env.num_envs
    actions.zero_()  # Taken as they were when sent.
    for request in (lambda: env.step_async(sent), lambda: env.step(sent), lambda: env.reset()):
        with pytest.raises(RuntimeError, match="A step is in flight"):
            request()
    split = env.step_wait()
    whole = reference.step(sent, indices)
    assert not env.in_flight and torch.equal(split[0], whole[0]) and split[1:] == whole[1:]
    with pytest.raises(RuntimeError, match="No step in flight"):
        env.step_wait()
    with pytest.raises(ValueError, match="actions for all"):
        env.step_async(torch.zeros(env.num_envs + 1, 2))
    assert not env.in_flight


@pytest.mark.parametrize(
    "ids",
    [[np.zeros(4, np.int64), None], [None, np.zeros(4, np.int64)], [np.zeros(4, np.int64), np.zeros(3, np.int64)]],
)
def test_batched_instructions_must_agree(ids):
    from sold.envs.vector import _batch_instruction_ids

    with pytest.raises(ValueError, match="differ in presence or length"):
        _batch_instruction_ids(ids)


def test_vector_env_replaces_the_instructions_of_the_environments_it_resets():
    factory = functools.partial(fakes.make_fake_env, max_episode_steps=4, instruction={"max_length": 4})
    env = VectorEnv(factory, num_envs=2, seed=0)
    try:
        env.reset()
        before = env.instruction_ids
        env.reset([1])  # Worker 1's second instruction; worker 0 keeps its episode's.
        assert env.instruction_ids.tolist() == [[352, 646, 0, 0], [352, 646, 0, 0]]
        assert before.tolist() == [[352, 646, 0, 0], [352, 12, 8, 269]]  # Replaced out of place.
    finally:
        env.close()


def test_replacing_instructions_of_some_environments():
    from sold.envs.vector import replace_instruction_ids

    ids = np.array([1, 2, 0])
    assert replace_instruction_ids(None, [1], 3, [None]) is None
    with pytest.raises(ValueError, match="Reset every environment before resetting some"):
        replace_instruction_ids(None, [1], 3, [ids])
    assert (
        replace_instruction_ids(torch.ones(2, 3, dtype=torch.int64), [0, 1], 2, [ids, ids]).tolist() == [[1, 2, 0]] * 2
    )
    for current, new in [(torch.ones(2, 3, dtype=torch.int64), [None]), (torch.ones(2, 4, dtype=torch.int64), [ids])]:
        with pytest.raises(ValueError, match="differ in presence or length"):
            replace_instruction_ids(current, [1], 2, new)


def test_vector_env_raises_the_errors_of_its_workers():
    with pytest.raises(RuntimeError, match="(?s)Environment worker 0 failed.*broken environment"):
        VectorEnv(fakes.make_broken_env, num_envs=1)


def test_vector_env_terminates_workers_that_do_not_end():
    class StuckProcess:
        terminated = False

        def join(self, timeout):
            self.timeout = timeout

        def is_alive(self):
            return not self.terminated

        def terminate(self):
            self.terminated = True

    env = object.__new__(VectorEnv)
    env.closed, env.connections, env.processes, env._in_flight, env._unread = False, [], [StuckProcess()], None, []
    env.close()
    assert env.processes[0].timeout == 10 and env.processes[0].terminated


# A 512x512 frame (768 KiB) is beyond a pipe's buffer (208 KiB): its worker's send blocks until the reply is read, and
# a worker that never gets to read the close is only terminated after close's 10 s join. close reads the reply first.
BIG = dict(image_size=(512, 512), max_episode_steps=4)


def _closes_quickly(env):
    start = time.perf_counter()
    env.close()
    return time.perf_counter() - start < 5 and not any(process.is_alive() for process in env.processes)


def test_vector_env_closes_with_a_step_in_flight_whose_reply_fills_the_pipe():
    env = VectorEnv(functools.partial(fakes.make_seeded_fake_env, **BIG), num_envs=1)
    env.reset()
    env.step_async(torch.zeros(1, 2))
    assert _closes_quickly(env)


def test_vector_env_closes_quickly_when_a_worker_fails_before_the_others_replies_are_read():
    env = VectorEnv(functools.partial(fakes.make_env_failing_from_seed_1000, **BIG), num_envs=2)
    env.reset()
    env.step_async(torch.zeros(2, 2), [1, 0])  # Worker 1's error is read first; worker 0's frame is left unread.
    with pytest.raises(RuntimeError, match="Environment worker 1 failed"):
        env.step_wait()
    assert env.closed and _closes_quickly(env)


def test_vector_env_closes_quickly_when_sending_a_step_fails_partway():
    env = VectorEnv(functools.partial(fakes.make_seeded_fake_env, **BIG), num_envs=3)
    env.reset()
    env.connections[2].close()  # Workers 0 and 1 get the step, worker 2 cannot.
    start = time.perf_counter()
    with pytest.raises(RuntimeError, match="Environment worker 2 is gone"):
        env.step_async(torch.zeros(3, 2))
    assert env.closed and time.perf_counter() - start < 5 and not env.in_flight
    for process in env.processes[:2]:
        process.join(5)
        assert not process.is_alive()


def test_vector_env_close_skips_the_replies_of_unresponsive_or_ended_workers():
    class Connection:
        def __init__(self, poll):
            self.result, self.sent, self.closed = poll, [], False

        def poll(self, timeout):
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

        def recv(self):
            raise AssertionError("nothing to read")

        def send(self, message):
            self.sent.append(message)

        def close(self):
            self.closed = True

    env = object.__new__(VectorEnv)
    env.connections = [Connection(False), Connection(EOFError()), Connection(OSError())]
    env.closed, env.processes, env._in_flight, env._unread = False, [], [0, 1, 2], [0, 1, 2]
    env.close()
    assert not env.in_flight and not env._unread
    assert all(c.sent == [("close", None)] and c.closed for c in env.connections)


def test_env_worker_serves_requests(monkeypatch):
    """The worker loop run in this process (coverage does not see the spawned workers)."""
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    random_state, numpy_state = random.getstate(), np.random.get_state()  # The worker seeds both.
    seeds = []

    def factory(seed):
        seeds.append(seed)
        return fakes.make_fake_env(seed=seed)

    connection, child = multiprocessing.Pipe()
    for request in [("reset", None), ("step", np.zeros(2, np.float32)), ("close", None)]:
        connection.send(request)
    env_worker(child, factory, 7)
    replies = [connection.recv() for _ in range(4)]
    assert seeds == [7] and [status for status, _ in replies] == ["ok"] * 4
    observation_space, _, max_episode_steps = replies[0][1]  # The worker's first reply: the environment's spaces.
    assert observation_space.shape == (3, 16, 16) and max_episode_steps == 8 and replies[2][1][2] is False
    obs, instruction_ids = replies[1][1]
    assert obs.shape == (3, 16, 16) and instruction_ids is None  # No instruction without StaticInstruction.

    connection, child = multiprocessing.Pipe()
    for request in [("reset", None), ("close", None)]:
        connection.send(request)
    env_worker(child, lambda seed: fakes.make_fake_env(seed=seed, instruction={"max_length": 4}), 7)
    connection.recv()
    assert connection.recv()[1][1].tolist() == [352, 12, 8, 269]  # Seed 7: the second fake instruction.

    connection, child = multiprocessing.Pipe()
    connection.send(("render", None))
    env_worker(child, factory, 7)
    connection.recv()
    status, message = connection.recv()
    assert status == "error" and "Unknown command: render" in message
    random.setstate(random_state)
    np.random.set_state(numpy_state)
