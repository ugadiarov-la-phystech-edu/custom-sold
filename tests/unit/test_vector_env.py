"""envs/vector.py: batches of environments."""

import functools
import multiprocessing
import numpy as np
import pytest
import random
import signal
from sold.envs.vector import SingleEnv, VectorEnv, check_indices, env_worker
from tests import fakes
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
    env.closed, env.connections, env.processes = False, [], [StuckProcess()]
    env.close()
    assert env.processes[0].timeout == 10 and env.processes[0].terminated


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
