"""utils/training.py: seeding, summary, the progress bar and the OnlineModule training loop."""

from collections import deque
import copy
import functools
import logging
import numpy as np
import os
from pathlib import Path
import pytest
import random
from sold.data.ring_buffer import RingBufferDataset
from sold.envs.vector import SingleEnv
from sold.envs.wrappers.action_repeat import SIMULATOR_SUCCESSES
from sold.utils import training
from sold.utils.episode_runner import EpisodeRunner, EpisodeSuccess, average_success_metrics
from sold.utils.profiling import Timings
from sold.utils.training import ProgressBar, print_summary, resolve_device, set_seed
from tests import fakes
from tests.conftest import SUCCESS_METRICS, add_episode, fit_sold, make_episode, make_tiny_sold, read_metrics
from tests.unit.test_profiling import FakeEvent
import torch
from types import SimpleNamespace
from unittest import mock
import warnings


def test_set_seed_is_reproducible(monkeypatch):
    def draw():
        return random.random(), np.random.rand(), torch.rand(1).item()

    set_seed(3)
    first = draw()
    set_seed(3)
    assert draw() == first
    assert os.environ["PYTHONHASHSEED"] == "3"

    cuda_seed = mock.Mock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed", cuda_seed)
    set_seed(5)
    cuda_seed.assert_called_once_with(5)


def test_resolve_device(monkeypatch):
    assert resolve_device("cpu") == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda")


def test_print_summary(monkeypatch, capsys):
    hydra_config = SimpleNamespace(runtime=SimpleNamespace(output_dir="/out/dir"))
    monkeypatch.setattr(training.hydra.core.hydra_config.HydraConfig, "get", staticmethod(lambda: hydra_config))
    cfg = SimpleNamespace(
        model=SimpleNamespace(env=SimpleNamespace(name="PushRed"), max_steps=1234567), experiment="exp"
    )
    print_summary(cfg)
    out = capsys.readouterr().out
    for text in ["Output Dir:", "/out/dir", "Task:", "PushRed", "Max steps:", "1,234,567", "Experiment:", "exp"]:
        assert text in out


def test_progress_bar_describes_steps_episodes_and_eval_return():
    with ProgressBar(total=99, enabled=False) as bar:
        bar.update(12, -1)
        task = bar.progress.tasks[0]
        assert (task.description, task.completed, task.total) == ("Steps 12, Episodes 0", 12, 99)
        bar.eval_return = 1.5
        bar.update(21, 2)
        assert bar.progress.tasks[0].description == "Steps 21, Episodes 2, eval return 1.50"
    assert ProgressBar(total=1).progress.disable  # No terminal under pytest.
    assert not ProgressBar(total=1, enabled=True).progress.disable


def test_online_module_initial_state(tiny_sold):
    assert tiny_sold.num_steps == 0 and tiny_sold.num_episodes == -1
    assert tiny_sold.num_envs == 1 and isinstance(tiny_sold.env, SingleEnv)  # A plain env is a batch of one.
    assert tiny_sold.last_action.shape == (1, 2) and torch.isnan(tiny_sold.last_action).all()
    assert "last_action" not in tiny_sold.state_dict()  # Not persistent: the checkpoint keys stay as they were.
    assert tiny_sold.sequence_length == 3 + 2
    assert tiny_sold.device == torch.device("cpu") and tiny_sold.replay_buffer is None
    assert {"max_steps", "optimization", "profile", "autoencoder"} <= set(tiny_sold.hparams)
    assert "env" not in tiny_sold.hparams


def test_online_module_runner_updates_the_last_action(tiny_sold):
    tiny_sold.runner.play_episode(mode="eval")
    assert not torch.isnan(tiny_sold.last_action).any()  # select_action reads it to encode the next observation.


# ----------------------------------------------------------------------------- episode runner
def _runner(timings=None, **env_kwargs):
    env = SingleEnv(fakes.make_fake_env(**env_kwargs))
    calls = []

    def policy(obs, is_first, mode):
        calls.append((is_first.tolist(), mode))
        return torch.full((obs.shape[0], 2), 0.5)

    return EpisodeRunner(env, policy, timings), calls


def test_episode_runner_passes_the_episodes_instruction_to_the_policy():
    calls = []

    def policy(obs, is_first, mode, instruction):
        calls.append(instruction.clone())
        return torch.zeros(obs.shape[0], 2)

    runner = EpisodeRunner(SingleEnv(fakes.make_fake_env(instruction={"max_length": 4})), policy)
    runner.reset()
    runner.step("train")
    runner.step("train")
    assert torch.equal(runner.instruction, torch.tensor([[352, 646, 0, 0]]))
    assert [call.tolist() for call in calls] == [[[352, 646, 0, 0]]] * 2
    runner.done[:] = True
    runner.play_episode()
    assert calls[-1].tolist() == [[352, 12, 8, 269]]  # The next episode's instruction.


def test_episode_runner_gives_a_restarted_environment_its_new_instruction():
    calls = []

    def policy(obs, is_first, mode, instruction):
        calls.append(instruction.clone())
        return torch.zeros(obs.shape[0], 2)

    env = fakes.FakeBatchEnv(2, episode_lengths=[1, 8], instruction={"max_length": 4})
    runner = EpisodeRunner(env, policy)
    runner.reset()
    assert runner.step("eval")[3] == [True, False]
    runner.reset([0])
    runner.step("eval")
    first, restarted = calls
    assert first.tolist() == [[352, 646, 0, 0], [352, 12, 8, 269]]  # Environments seeded 0 and 1.
    assert restarted.tolist() == [[352, 12, 8, 269], [352, 12, 8, 269]]  # Environment 0's next instruction.


def test_episode_runner_times_collection_and_evaluation_separately():
    timings = Timings()
    runner, _ = _runner(timings)
    runner.reset()
    runner.step("train")
    assert set(timings.summary()) == {"collect/env_reset", "collect/action_selection", "collect/env_step"}
    runner.done[:] = True
    runner.play_episode()
    assert set(timings.summary()) == {"eval/env_reset", "eval/action_selection", "eval/env_step"}


def test_episode_runner_steps_and_marks_the_first_step():
    runner, calls = _runner()
    assert runner.all_done and runner.obs is None
    first = runner.reset()
    assert torch.equal(first, runner.obs) and not runner.done.any()
    assert first.shape == (1, 3, 16, 16)
    runner.step("random")
    indices, obs, rewards, dones, infos = runner.step("train")
    assert torch.equal(runner.action, torch.full((1, 2), 0.5))
    assert calls == [([True], "random"), ([False], "train")]
    assert indices == [0] and torch.equal(obs, runner.obs) and dones == [False] and len(rewards) == len(infos) == 1
    runner.reset()
    assert runner.is_first.tolist() == [True]


def test_episode_runner_plays_whole_episodes_with_rendering():
    runner, calls = _runner()
    episode = runner.play_episode("eval", render=lambda env: torch.zeros(3, 4, 4))
    assert len(episode["obs"]) == len(episode["rendered"]) == 9 and len(episode["reward"]) == 8
    assert "last_step_success" in episode["success_metrics"] and runner.all_done
    assert calls[0] == ([True], "eval") and all(is_first == [False] for is_first, _ in calls[1:])
    assert "rendered" not in runner.play_episode("train")


def test_episode_runner_requires_a_finished_episode():
    runner, _ = _runner()
    runner.reset()
    with pytest.raises(RuntimeError, match="must have terminated"):
        runner.play_episode()


def test_episode_runner_without_success_info(monkeypatch):
    runner, _ = _runner()
    original_step = runner.env.unwrapped.step
    monkeypatch.setattr(runner.env.unwrapped, "step", lambda action: original_step(action)[:3] + ({},))
    episode = runner.play_episode(mode="train")
    assert episode["success_metrics"] == {}


# --------------------------------------------------------------------- an episode's success (EpisodeSuccess)
def _episode_success(successes, last_n=5):
    """The metrics of an episode whose steps report successes (None: a step that reports none)."""
    tracker = EpisodeSuccess(last_n)
    for success in successes:
        tracker.add({} if success is None else {"success": success})
    return tracker.metrics()


@pytest.mark.parametrize("successes", [[], [None], [None, None, None]])
def test_an_episode_without_success_reports_has_no_success_metrics(successes):
    assert _episode_success(successes) == {}


@pytest.mark.parametrize(
    "successes, last_n, expected",
    [
        ([True] * 4, 5, dict(last_step_success=1.0, mean_success=1.0, last_n_mean_success=1.0, max_success=1.0)),
        ([False] * 4, 5, dict(last_step_success=0.0, mean_success=0.0, last_n_mean_success=0.0, max_success=0.0)),
        # Achieved in the middle, lost by the end.
        (
            [False, True, True, False, False, False],
            3,
            dict(last_step_success=0.0, mean_success=2 / 6, last_n_mean_success=0.0, max_success=1.0),
        ),
        # Achieved in the last steps only.
        (
            [False] * 6 + [True, True],
            3,
            dict(last_step_success=1.0, mean_success=2 / 8, last_n_mean_success=2 / 3, max_success=1.0),
        ),
        # Flickering.
        (
            [True, False] * 4,
            3,
            dict(last_step_success=0.0, mean_success=0.5, last_n_mean_success=1 / 3, max_success=1.0),
        ),
    ],
)
def test_an_episodes_success_metrics(successes, last_n, expected):
    metrics = _episode_success(successes, last_n)
    assert metrics == pytest.approx(expected) and set(metrics) == set(expected)


def test_the_last_n_window():
    successes = [True] * 10 + [False, True, False, False]
    assert _episode_success(successes, 1)["last_n_mean_success"] == 0.0  # The last step's, as last_step_success.
    assert _episode_success(successes)["last_step_success"] == 0.0
    assert _episode_success(successes, 4)["last_n_mean_success"] == 0.25  # Exactly the last 4 of 14.
    assert _episode_success(successes, 5)["last_n_mean_success"] == 0.4
    assert _episode_success(successes, 14)["last_n_mean_success"] == pytest.approx(11 / 14)  # The whole episode.
    short = _episode_success([True, False, True], last_n=5)  # Shorter than N: all its steps.
    assert short["last_n_mean_success"] == short["mean_success"] == pytest.approx(2 / 3)


def _repeated_episode_success(simulator_successes, last_n=5):
    """The metrics of an episode with an action repeat: each step reports the successes of its simulator steps, and
    its own success is the last one's."""
    tracker = EpisodeSuccess(last_n)
    for successes in simulator_successes:
        tracker.add({"success": successes[-1], SIMULATOR_SUCCESSES: successes})
    return tracker.metrics()


@pytest.mark.parametrize(
    "last_n, expected",
    [(1, 0.0), (3, 0.0), (4, 0.25), (5, 0.4), (6, 1 / 3), (12, 1 / 3)],
)
def test_the_last_n_window_counts_simulator_steps(last_n, expected):
    # Simulator steps: F T | T F | F F; the last one is unsuccessful.
    metrics = _repeated_episode_success([[False, True], [True, False], [False, False]], last_n)
    assert metrics["last_n_mean_success"] == pytest.approx(expected)
    assert metrics["last_step_success"] == 0.0 and metrics["mean_success"] == pytest.approx(2 / 6)
    assert metrics["max_success"] == 1.0
    # Successful only at a simulator step that ends no agent step: mean_success and max_success still see it.
    assert _repeated_episode_success([[True, False], [False, False]], 1) == dict(
        last_step_success=0.0, mean_success=0.25, last_n_mean_success=0.0, max_success=1.0
    )


def test_simulator_step_successes_of_none_count_as_unsuccessful():
    metrics = _repeated_episode_success([[None, True], [True, None]], last_n=3)
    assert metrics == pytest.approx(dict(mean_success=0.5, last_n_mean_success=2 / 3, max_success=1.0))
    assert _repeated_episode_success([[None, None], [None, None]]) == {}
    # Reported at an earlier simulator step only: no last_step_success, but the others.
    assert _repeated_episode_success([[False, None]]) == dict(
        mean_success=0.0, last_n_mean_success=0.0, max_success=0.0
    )


def test_max_success_bounds_last_n_mean_success_over_simulator_steps():
    rng = np.random.default_rng(1)
    for _ in range(200):
        steps = [[bool(r < 0.3) for r in rng.random(int(rng.integers(1, 4)))] for _ in range(int(rng.integers(1, 15)))]
        metrics = _repeated_episode_success(steps, int(rng.integers(1, 10)))
        assert all(0.0 <= value <= 1.0 for value in metrics.values())
        assert metrics["max_success"] >= max(metrics["mean_success"], metrics["last_n_mean_success"])
        assert metrics["max_success"] == float(any(any(successes) for successes in steps))


def test_a_success_of_none_is_no_report():
    tracker = EpisodeSuccess(2)
    for info in [{"success": None}, {"success": True}, {"success": None}]:
        tracker.add(info)
    assert tracker.metrics() == pytest.approx(dict(mean_success=1 / 3, last_n_mean_success=0.5, max_success=1.0))
    assert _episode_success([None]) == {} and EpisodeSuccess(1).metrics() == {}


def test_steps_without_a_report_count_as_unsuccessful():
    metrics = _episode_success([None, True, None, None], last_n=2)
    assert metrics == pytest.approx(dict(mean_success=0.25, last_n_mean_success=0.0, max_success=1.0))
    assert "last_step_success" not in metrics  # The last step reported none.
    metrics = _episode_success([False, None, None], last_n=2)  # Reported at the first step only.
    assert metrics == pytest.approx(dict(mean_success=0.0, last_n_mean_success=0.0, max_success=0.0))
    assert _episode_success([None, None, True], last_n=2) == pytest.approx(
        dict(last_step_success=1.0, mean_success=1 / 3, last_n_mean_success=0.5, max_success=1.0)
    )


def test_successes_are_read_as_truth_values():
    truthy = _episode_success([1, np.bool_(True), np.float32(2.0)], last_n=3)
    falsy = _episode_success([0, np.bool_(False), 0.0], last_n=3)
    assert set(truthy.values()) == {1.0} and set(falsy.values()) == {0.0}
    assert all(type(value) is float for value in truthy.values())


def test_success_metrics_bounds_and_order_on_random_episodes():
    rng = np.random.default_rng(0)
    for _ in range(200):
        length, last_n = int(rng.integers(1, 30)), int(rng.integers(1, 10))
        successes = [None if r < 0.2 else bool(r < 0.6) for r in rng.random(length)]
        metrics = _episode_success(successes, last_n)
        if all(success is None for success in successes):
            assert metrics == {}
            continue
        assert all(0.0 <= value <= 1.0 for value in metrics.values())
        assert metrics["max_success"] >= max(metrics["mean_success"], metrics["last_n_mean_success"])
        assert metrics["max_success"] == float(any(successes))


@pytest.mark.parametrize("last_n", [0, -3, 2.5, True, "5"])
def test_the_last_n_window_has_at_least_one_step(last_n):
    with pytest.raises(ValueError, match="last_n"):
        EpisodeSuccess(last_n)


def test_average_success_metrics():
    assert average_success_metrics([]) == {} == average_success_metrics([{}, {}])
    episodes = [
        dict(last_step_success=1.0, mean_success=0.5, last_n_mean_success=1.0, max_success=1.0),
        dict(mean_success=0.25, last_n_mean_success=0.0, max_success=1.0),  # Its last step reported no success.
        {},  # Reported none: not counted.
    ]
    assert average_success_metrics(episodes) == pytest.approx(
        dict(last_step_success=1.0, mean_success=0.375, last_n_mean_success=0.5, max_success=1.0)
    )


# ------------------------------------------------------------------------- success statistics
def _success_runner(actions, num_envs=1, **env_kwargs):
    """A runner of fake environments (successful while their x position is above 0.05) whose policy plays x actions
    from actions, in order, for every environment."""
    steps = iter(actions)

    def policy(obs, is_first, mode):
        return torch.tensor([[next(steps), 0.0]] * obs.shape[0], dtype=torch.float32)

    if num_envs == 1:
        return EpisodeRunner(SingleEnv(fakes.make_fake_env(**env_kwargs)), policy)
    return EpisodeRunner(fakes.FakeBatchEnv(num_envs, **env_kwargs), policy)


def _reported(runner, report):
    """Make the runner's (single) environment report success only at the steps t (1-based) where report(t) is True."""
    unwrapped = runner.env.unwrapped
    original_step = unwrapped.step

    def step(action):
        obs, reward, done, info = original_step(action)
        return obs, reward, done, info if report(unwrapped.t) else {}

    unwrapped.step = step


def test_played_episodes_have_their_success_metrics():
    runner = _success_runner([1, 1, -1, -1, -1, 1], max_episode_steps=6)
    episode = runner.play_episode("eval")
    # x: 0.1, 0.2, 0.1, 0.0, -0.1, 0.0: successful at the first three of the 6 steps, not at the last.
    assert len(episode["reward"]) == 6
    assert episode["success_metrics"] == pytest.approx(
        dict(last_step_success=0.0, mean_success=0.5, last_n_mean_success=2 / 5, max_success=1.0)
    )


@pytest.mark.parametrize("last_n, expected", [(1, 0.0), (2, 0.0), (4, 0.25), (6, 0.5), (10, 0.5)])
def test_played_episodes_use_the_last_n_steps(last_n, expected):
    runner = _success_runner([1, 1, -1, -1, -1, 1], max_episode_steps=6)
    episode = runner.play_episode("eval", success_last_n=last_n)
    assert episode["success_metrics"]["last_n_mean_success"] == pytest.approx(expected)


def test_played_episodes_count_simulator_steps_in_the_window():
    runner = _success_runner([0.3, 1, -1, -1], max_episode_steps=4, action_repeat=2)
    # x per simulator step: 0.03 0.06 | 0.16 0.26 | 0.16 0.06 | -0.04 -0.14; successful above 0.05.
    episode = runner.play_episode("eval", success_last_n=5)
    assert len(episode["reward"]) == 4
    assert episode["success_metrics"] == pytest.approx(
        dict(last_step_success=0.0, mean_success=5 / 8, last_n_mean_success=3 / 5, max_success=1.0)
    )


def test_played_episodes_of_unequal_lengths_have_their_own_windows():
    runner = _success_runner([1] * 20, num_envs=2, episode_lengths=[2, 5])
    episodes = runner.play_episodes("eval", 3, success_last_n=3)  # Environment 0 plays episodes 0 and 2.
    assert [len(episode["reward"]) for episode in episodes] == [2, 5, 2]
    # x > 0.05 from the first step on; the 2-step episodes are shorter than the window: all their steps.
    assert all(
        episode["success_metrics"]
        == dict(last_step_success=1.0, mean_success=1.0, last_n_mean_success=1.0, max_success=1.0)
        for episode in episodes
    )


def test_a_restarted_episode_does_not_carry_the_previous_ones_success(monkeypatch):
    runner = _success_runner([1] * 20, max_episode_steps=4)
    unwrapped = runner.env.unwrapped
    original_step, steps = unwrapped.step, []

    def step(action):  # Successful during the first episode only.
        obs, reward, done, info = original_step(action)
        steps.append(1)
        return obs, reward, done, {"success": len(steps) <= 4}

    monkeypatch.setattr(unwrapped, "step", step)
    first, second = runner.play_episodes("eval", 2, success_last_n=8)
    assert first["success_metrics"]["max_success"] == 1.0 and first["success_metrics"]["mean_success"] == 1.0
    assert second["success_metrics"] == dict(
        last_step_success=0.0, mean_success=0.0, last_n_mean_success=0.0, max_success=0.0
    )


def test_played_episodes_count_the_steps_that_report_success():
    runner = _success_runner([1] * 6, max_episode_steps=6)
    _reported(runner, lambda t: t % 2 or t == 6)  # Steps 1, 3, 5 and 6, all successful (x > 0.05).
    episode = runner.play_episode("eval")
    # Per step of the episode: unreported steps count as unsuccessful.
    assert episode["success_metrics"] == pytest.approx(
        dict(last_step_success=1.0, mean_success=4 / 6, last_n_mean_success=3 / 5, max_success=1.0)
    )


def test_an_episode_whose_last_step_reports_no_success_has_no_last_step_success():
    runner = _success_runner([1] * 6, max_episode_steps=6)
    _reported(runner, lambda t: t != 6)
    episode = runner.play_episode("eval", render=lambda env: torch.zeros(1))  # Rendering too.
    assert episode["success_metrics"] == pytest.approx(
        dict(mean_success=5 / 6, last_n_mean_success=4 / 5, max_success=1.0)
    )


def test_played_episodes_need_a_window_of_at_least_one_step():
    runner = _success_runner([1] * 6, max_episode_steps=6)
    with pytest.raises(ValueError, match="last_n"):
        runner.play_episodes("eval", 1, success_last_n=0)
    assert runner.all_done


# ----------------------------------------------------------------------------- round logging
def _with_fake_logger(tiny_sold, num_steps=30):
    tiny_sold.logger = mock.Mock()
    tiny_sold.num_steps = num_steps
    return tiny_sold.logger


def test_log_round_writes_losses_gradient_norms_and_timings(tiny_sold):
    logger = _with_fake_logger(tiny_sold)
    expected_norms = {}
    for name in tiny_sold.GRADIENT_NORMS:
        param = next(getattr(tiny_sold, name).parameters())
        param.grad = torch.full_like(param, 3.0)
        expected_norms[f"gradients/{name}"] = 3.0 * np.sqrt(param.numel())
    tiny_sold.log_round(
        tiny_sold.update_metrics({"actor_loss": torch.tensor(0.5), "predicted_rewards": torch.zeros(1)})
    )
    (metrics,), kwargs = logger.log_metrics.call_args
    assert kwargs == {"step": 30}
    assert metrics["train/actor_loss"] == 0.5 and "train/predicted_rewards" not in metrics
    assert {name: norm.item() for name, norm in metrics.items() if name.startswith("gradients/")} == pytest.approx(
        expected_norms
    )
    assert "timing/learn/logging_ms" in metrics and metrics["timing/env_steps_per_second"] > 0
    assert not any(name.startswith("memory/") for name in metrics)


def test_log_round_without_profiling_writes_no_timings(tiny_sold):
    logger = _with_fake_logger(tiny_sold)
    tiny_sold.timings.enabled = False
    tiny_sold.GRADIENT_NORMS = ()
    tiny_sold.num_updates_this_run = 7
    tiny_sold.log_round(tiny_sold.update_metrics({"critic_loss": torch.tensor(1.0)}))
    assert logger.log_metrics.call_args.args[0] == {"train/critic_loss": torch.tensor(1.0), "train/updates_this_run": 7}


def test_log_round_on_a_gpu_drains_it_and_logs_peak_memory(tiny_sold, monkeypatch):
    logger = _with_fake_logger(tiny_sold)
    synchronized, reset = [], []
    monkeypatch.setattr(torch.cuda, "synchronize", synchronized.append)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 2**30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 2**31)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset.append)
    monkeypatch.setattr(type(tiny_sold), "device", property(lambda self: torch.device("cuda")))
    tiny_sold.timings.event_factory = FakeEvent
    tiny_sold.GRADIENT_NORMS = ()
    tiny_sold.log_round({})
    metrics = logger.log_metrics.call_args.args[0]
    assert [device.type for device in synchronized] == ["cuda"] and len(reset) == 1
    assert metrics["memory/gpu_peak_allocated_gb"] == 1.0 and metrics["memory/gpu_peak_reserved_gb"] == 2.0
    assert {"timing/learn/gpu_drain_ms", "timing/learn/logging_ms"} <= set(metrics)


# ----------------------------------------------------------------------------- training runs
def _fit(tmp_path, save_replay_buffer=True, **overrides):
    sold = make_tiny_sold(save_replay_buffer=save_replay_buffer, **overrides)
    logger = fit_sold(sold, tmp_path)
    return sold, logger


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("fit")
    torch.manual_seed(0)
    sold, logger = _fit(tmp_path)
    return sold, Path(logger.log_dir)


def test_fit_collects_until_max_steps(fitted):
    sold, _ = fitted
    assert sold.num_steps == 40
    # 40 steps of 8-step episodes, plus the initial reset.
    assert sold.num_episodes == 4
    assert sold.replay_buffer.num_episodes == 5 and sold.replay_buffer.num_timesteps == 45
    assert len(sold.optimizers) == 4


def test_fit_stops_after_the_seed_round_when_max_steps_is_reached(tmp_path):
    sold, logger = _fit(tmp_path, max_steps=10)  # num_seed is 10: no round of updates follows.
    assert sold.num_steps == 10
    assert not any("train/dynamics_loss" in record for record in read_metrics(logger.log_dir))


def test_fit_evaluates_and_checkpoints(fitted):
    _, log_dir = fitted
    checkpoints = sorted(p.name for p in (log_dir / "checkpoints").glob("*.ckpt"))
    assert len(checkpoints) == 2
    assert checkpoints[0].startswith("sold-steps=0-episode=0-eval_episode_return=")
    # Evaluation is due at step 20 but waits for the episode to end (step 24).
    assert checkpoints[1].startswith("sold-steps=24-episode=3-eval_episode_return=")
    videos = os.listdir(log_dir / "videos")
    assert {"eval_episode_0-step=0.mp4", "eval_episode_1-step=0.mp4", "train_episode_2-step=24.mp4"} <= set(videos)


@pytest.fixture
def buffer_warnings(monkeypatch):
    """The replay buffer's warnings, recorded where they are raised: an environment package imported by some runs
    replaces warnings.showwarning, which pytest.warns relies on."""
    from sold.data import ring_buffer

    messages = []
    monkeypatch.setattr(
        ring_buffer, "warnings", SimpleNamespace(warn=lambda message, **kwargs: messages.append(message))
    )
    return messages


def test_fit_stores_no_episode_shorter_than_its_sequences(tmp_path, buffer_warnings):
    """3-step episodes have 4 observations, fewer than sequence_length=5 (num_context 2 + imagination_horizon 3)."""
    sold, logger = _fit(tmp_path, env=fakes.make_fake_env(episode_length=3), max_steps=20)  # They end on their own.
    assert any("not stored, and no episode is stored yet" in message for message in buffer_warnings)
    assert sold.sequence_length == 5 and sold.num_steps == 20 and sold.num_episodes == 6  # The 7th is unfinished.
    assert sold.replay_buffer.num_episodes == 0 and sold.replay_buffer.info.num_skipped_episodes == 6
    records = read_metrics(logger.log_dir)
    assert not any("train/dynamics_loss" in record for record in records)  # Nothing to sample, no updates.
    assert [r["train/skipped_episodes"] for r in records if "train/skipped_episodes" in r][-1] == 6
    returns = [r["train/episode_return"] for r in records if "train/episode_return" in r]
    assert len(returns) == 6 and all(np.isfinite(returns))  # Skipped episodes still report their returns.


def test_fit_stores_episodes_of_exactly_sequence_length(tmp_path):
    sold, logger = _fit(tmp_path, env=fakes.make_fake_env(episode_length=4), max_steps=20)
    assert set(sold.replay_buffer.episode_lengths) == {5} and sold.replay_buffer.info.num_skipped_episodes == 0
    assert any("train/dynamics_loss" in record for record in read_metrics(logger.log_dir))


def test_fit_keeps_only_the_last_checkpoint_when_asked(tmp_path):
    sold, logger = _fit(tmp_path, save_replay_buffer=False, keep_last_checkpoint_only=True)
    checkpoints_dir = Path(logger.log_dir) / "checkpoints"
    checkpoints = [p.name for p in checkpoints_dir.glob("*.ckpt")]
    assert len(checkpoints) == 1 and checkpoints[0].startswith("sold-steps=24-episode=3-")  # The one of step 0 is gone.
    assert sold.hparams["keep_last_checkpoint_only"] is True
    # The remaining checkpoint resumes.
    resumed = make_tiny_sold(max_steps=50)
    fit_sold(resumed, tmp_path / "second", checkpoint=checkpoints_dir / checkpoints[0])
    assert resumed.num_steps == 54


def test_delete_other_checkpoints_spares_the_kept_one_and_other_files(tiny_sold, tmp_path):
    tiny_sold.logger = SimpleNamespace(log_dir=str(tmp_path))
    checkpoints_dir = tiny_sold.checkpoints_dir
    for name in ["sold-steps=0-episode=0-eval_episode_return=1.0.ckpt", "sold-steps=24-episode=3.ckpt", "notes.txt"]:
        (checkpoints_dir / name).touch()
    (checkpoints_dir / "replay_buffer-steps=24-episode=3").mkdir()
    tiny_sold.delete_other_checkpoints(checkpoints_dir / "sold-steps=24-episode=3.ckpt")
    expected = ["notes.txt", "replay_buffer-steps=24-episode=3", "sold-steps=24-episode=3.ckpt"]
    assert sorted(os.listdir(checkpoints_dir)) == expected


def test_fit_keeps_only_the_latest_replay_buffer_copy(fitted):
    _, log_dir = fitted
    copies = sorted(p.name for p in (log_dir / "checkpoints").glob("replay_buffer-steps=*"))
    assert copies == ["replay_buffer-steps=24-episode=3"]
    copy_dir = log_dir / "checkpoints" / copies[0]
    assert sorted(os.listdir(copy_dir)) == ["action.dat", "bookkeeping.pt", "obs.dat", "reward.dat"]
    checkpoint = torch.load(sorted((log_dir / "checkpoints").glob("sold-steps=24*.ckpt"))[0], weights_only=False)
    assert checkpoint["num_steps"] == 24 and checkpoint["num_episodes"] == 3
    assert checkpoint["replay_buffer_path"] == copy_dir
    assert checkpoint["replay_buffer_capacity"] == 300 and checkpoint["replay_buffer_info"].num_episodes == 3
    assert set(checkpoint) >= {"state_dict", "optimizer_states", "hyper_parameters"}
    # The copied file describes the checkpoint's state, like the checkpoint keys.
    bookkeeping = RingBufferDataset.load_bookkeeping(copy_dir)
    assert bookkeeping["info"] == checkpoint["replay_buffer_info"] and bookkeeping["capacity"] == 300
    assert bookkeeping["episode_boundaries"] == checkpoint["replay_buffer_episode_boundaries"]


def test_fit_logs_metrics(fitted):
    _, log_dir = fitted
    records = read_metrics(log_dir)
    keys = set().union(*records)
    assert {
        "eval/episode_return",
        *(f"eval/{name}" for name in SUCCESS_METRICS),
        "train/episode_return",
        "train/buffer_size",
        "train/dynamics_loss",
        "train/reward_loss",
        "train/actor_loss",
        "train/critic_loss",
        "gradients/actor",
    } <= keys
    assert "eval/success_rate" not in keys  # Renamed eval/last_step_success.
    timed = {
        *(f"collect/{name}" for name in ["action_selection", "env_step", "env_reset"]),
        *(f"replay_buffer/{name}" for name in ["add_step", "sample"]),
        *(f"learn/{name}" for name in ["autoencoder", "imagination", "training_step", "visualization", "logging"]),
        *(
            f"learn/{model}_{part}"
            for model in ["dynamics", "reward", "actor", "critic"]
            for part in ["loss", "update"]
        ),
        "learn/critic_target",
        *(f"eval/{name}" for name in ["action_selection", "env_step", "env_reset", "video_logging", "checkpoint"]),
        "eval/total",
    }
    assert {f"timing/{name}_ms" for name in timed} | {"timing/env_steps_per_second"} <= keys
    assert [r["step"] for r in records] == sorted(r["step"] for r in records)
    images = os.listdir(log_dir / "images")
    for name in [
        "autoencoder_reconstruction",
        "dynamics_prediction",
        "reward_prediction",
        "reward_predictor_attention",
        "latent_imagination",
        "actor_attention",
    ]:
        assert any(image.startswith(name + "-step=") for image in images), name


def test_fit_resumes_from_its_own_checkpoint(fitted, tmp_path, caplog):
    _, log_dir = fitted
    latest = sorted((log_dir / "checkpoints").glob("*.ckpt"))[-1]
    sold = make_tiny_sold(max_steps=50)
    with caplog.at_level(logging.INFO, logger="sold.utils.training"):
        fit_sold(sold, tmp_path, checkpoint=latest)
    assert sold.num_steps == 54 and sold.num_episodes >= 3  # Rounds of 5 steps from step 24, until 50 is reached.
    assert sold.replay_buffer.num_episodes > 3  # The saved buffer (3 episodes) plus the new ones.
    copy_dir = log_dir / "checkpoints" / "replay_buffer-steps=24-episode=3"
    assert f"Restored 3 episodes (27 steps) of the replay buffer from {copy_dir}, described by" in caplog.text
    assert f"described by {copy_dir / 'bookkeeping.pt'}" in caplog.text


def test_fit_resumes_with_the_live_replay_buffer_without_a_copy(tmp_path, caplog):
    sold, logger = _fit(tmp_path / "first", save_replay_buffer=False)
    checkpoints_dir = Path(logger.log_dir) / "checkpoints"
    assert not list(checkpoints_dir.glob("replay_buffer-*"))
    latest = sorted(checkpoints_dir.glob("*.ckpt"))[-1]
    checkpoint = torch.load(latest, weights_only=False)
    live_dir = Path(logger.log_dir, "replay_buffer").resolve()
    assert checkpoint["replay_buffer_path"] == live_dir and checkpoint["replay_buffer_info"].num_episodes == 3
    assert checkpoint["replay_buffer_capacity"] == 300 and len(checkpoint["replay_buffer_episode_boundaries"]) == 3
    # The live file is newer than the checkpoint: it was rewritten before the fifth episode was stored.
    assert RingBufferDataset.load_bookkeeping(live_dir)["info"].num_episodes == 4

    resumed = make_tiny_sold(max_steps=50)
    with caplog.at_level(logging.INFO, logger="sold.utils.training"):
        fit_sold(resumed, tmp_path / "second", checkpoint=latest)
    assert f"Restored 4 episodes (36 steps) of the replay buffer from {live_dir}" in caplog.text
    assert resumed.num_steps == 54 and resumed.replay_buffer.num_episodes == 4 + 3  # Episodes end at 32, 40 and 48.
    assert np.array_equal(resumed.replay_buffer.ring_buffer["obs"][:36], sold.replay_buffer.ring_buffer["obs"][:36])


def test_fit_resumes_with_a_given_replay_buffer_directory(tmp_path, caplog):
    # Checkpoints of older runs point to no buffer; replay_buffer= names one with its bookkeeping.pt.
    sold, logger = _fit(tmp_path / "first", save_replay_buffer=False)
    latest = sorted((Path(logger.log_dir) / "checkpoints").glob("*.ckpt"))[-1]
    checkpoint = torch.load(latest, weights_only=False)
    old = {key: value for key, value in checkpoint.items() if not key.startswith("replay_buffer_")}
    torch.save(old, tmp_path / "old.ckpt")
    live_dir = Path(logger.log_dir, "replay_buffer").resolve()

    resumed = make_tiny_sold(max_steps=50)
    with caplog.at_level(logging.INFO, logger="sold.utils.training"):
        fit_sold(resumed, tmp_path / "second", checkpoint=tmp_path / "old.ckpt", replay_buffer=str(live_dir))
    assert f"Restored 4 episodes (36 steps) of the replay buffer from {live_dir}" in caplog.text
    assert np.array_equal(resumed.replay_buffer.ring_buffer["obs"][:36], sold.replay_buffer.ring_buffer["obs"][:36])

    (live_dir / "bookkeeping.pt").unlink()
    with pytest.raises(ValueError, match="rebuild the bookkeeping"):
        fit_sold(make_tiny_sold(), tmp_path / "third", checkpoint=tmp_path / "old.ckpt", replay_buffer=str(live_dir))
    with pytest.raises(ValueError, match="pass one"):
        fit_sold(make_tiny_sold(), tmp_path / "fourth", replay_buffer=str(live_dir))


def _optimizer_kernels(sold):
    return {(group["fused"], group["foreach"]) for optimizer in sold.optimizers for group in optimizer.param_groups}


def test_fit_uses_fused_optimizers_only_on_gpus_by_default(fitted):
    sold, _ = fitted
    assert not sold.fused_optimizers and _optimizer_kernels(sold) == {(None, None)}


def test_fused_and_unfused_optimizers_resume_from_each_others_checkpoints(fitted, tmp_path):
    _, log_dir = fitted
    latest = sorted((log_dir / "checkpoints").glob("*.ckpt"))[-1]
    saved = torch.load(latest, weights_only=False)["optimizer_states"]
    assert {group["fused"] for state in saved for group in state["param_groups"]} == {None}
    fused = make_tiny_sold(max_steps=30)
    fit_sold(fused, tmp_path / "fused", checkpoint=latest, fused_optimizers=True)
    assert fused.num_steps == 34 and _optimizer_kernels(fused) == {(True, None)}
    fused.save_checkpoint(tmp_path / "fused.ckpt")
    unfused = make_tiny_sold(max_steps=40)
    fit_sold(unfused, tmp_path / "unfused", checkpoint=tmp_path / "fused.ckpt")
    assert unfused.num_steps == 44 and _optimizer_kernels(unfused) == {(None, None)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fit_on_a_gpu_uses_fused_optimizers(tmp_path):
    sold = make_tiny_sold(max_steps=20, save_replay_buffer=False)
    fit_sold(sold, tmp_path, device="cuda")
    assert sold.fused_optimizers and _optimizer_kernels(sold) == {(True, None)}


def test_fit_without_saving_replay_buffer_and_with_finetuning(tmp_path):
    sold, logger = _fit(
        tmp_path,
        save_replay_buffer=False,
        finetune_autoencoder=True,
        max_steps=20,
        start_imagination_from_every=True,
        num_context=(1, 2),
    )
    assert sold.num_steps == 20
    assert not list(Path(logger.log_dir, "checkpoints").glob("replay_buffer-*"))
    assert "timing/learn/autoencoder_update_ms" in set().union(*read_metrics(logger.log_dir))
    checkpoint = torch.load(next(Path(logger.log_dir, "checkpoints").glob("*.ckpt")), weights_only=False)
    assert checkpoint["num_steps"] == 0 and checkpoint["replay_buffer_info"].is_empty  # Saved before any episode.
    assert checkpoint["replay_buffer_path"] == Path(logger.log_dir, "replay_buffer").resolve()


def test_fit_without_profiling_logs_no_timings(tmp_path):
    _, logger = _fit(tmp_path, max_steps=20, profile=False)
    records = read_metrics(logger.log_dir)
    assert records and not any(key.startswith("timing/") for key in set().union(*records))


# ------------------------------------------------------------------------ several environments
def test_update_count_keeps_the_updates_per_env_step(tiny_sold):
    tiny_sold.num_updates, tiny_sold.update_freq = 2, 25
    assert tiny_sold.update_count(25) == 2 and tiny_sold.update_carry == 0  # One environment: two updates per round.
    counts = [tiny_sold.update_count(32) for _ in range(25)]  # Eight environments: rounds of four batched steps.
    assert set(counts) == {2, 3} and sum(counts) == 32 * 25 * 2 // 25 and tiny_sold.update_carry == 0


def _batch_runner(episode_lengths):
    """A runner of len(episode_lengths) fake environments; its policy records the is_first it gets."""
    calls = []

    def policy(obs, is_first, mode):
        calls.append(is_first.tolist())
        return torch.zeros(obs.shape[0], 2)

    env = fakes.FakeBatchEnv(len(episode_lengths), episode_lengths=episode_lengths)
    return EpisodeRunner(env, policy), calls


def _steps_of(obs):
    return [image[2].max().item() // 20 for image in obs]  # FakePixelEnv shows its step in the blue channel.


def test_runner_steps_each_environment_until_its_own_episode_ends():
    runner, calls = _batch_runner([3, 8])
    runner.reset()
    for _ in range(2):
        assert runner.step("eval")[0] == [0, 1]
    indices, _, _, dones, _ = runner.step("eval")
    assert indices == [0, 1] and dones == [True, False] and runner.done.tolist() == [True, False]
    ended = runner.obs[0].clone()
    indices, obs, rewards, dones, infos = runner.step("eval")
    assert indices == [1] and obs.shape == (1, 3, 16, 16) and len(rewards) == len(dones) == len(infos) == 1
    assert torch.equal(runner.obs[0], ended) and _steps_of(runner.obs) == [3, 4]  # Environment 0 waits.
    # The policy sees every environment; one without an episode in progress as starting one (its action is dropped).
    assert calls == [[True, True], [False, False], [False, False], [True, False]]
    assert not runner.all_done


def test_runner_restarts_one_environment_while_the_others_go_on():
    runner, calls = _batch_runner([1, 8, 8])
    runner.reset()
    assert runner.step("eval")[3] == [True, False, False]
    first = runner.reset([0])
    assert first.shape == (1, 3, 16, 16) and torch.equal(runner.obs[0], first[0])
    assert runner.done.tolist() == [False] * 3 and runner.is_first.tolist() == [True, False, False]
    assert runner.step("eval")[0] == [0, 1, 2] and _steps_of(runner.obs) == [1, 2, 2]
    assert calls[-1] == [True, False, False] and runner.is_first.tolist() == [False] * 3


def test_runner_episodes_ending_together_end_the_batch():
    runner, _ = _batch_runner([2, 2])
    runner.reset()
    runner.step("eval")
    assert runner.step("eval")[3] == [True, True] and runner.all_done
    with pytest.raises(RuntimeError, match="No episode in progress"):
        runner.step("eval")


def test_runner_resets_some_environments_before_the_first_whole_reset():
    runner, _ = _batch_runner([8, 8])
    runner.reset([1])
    assert runner.obs.shape == (2, 3, 16, 16) and not runner.obs[0].any()
    assert runner.done.tolist() == [True, False] and runner.step("eval")[0] == [1]


def test_runner_plays_each_environments_share_of_the_episodes_in_order():
    """Environment i plays episodes i, i + 3, ...; each restarts as soon as its episode ends."""
    runner, _ = _batch_runner([2, 5, 3])
    episodes = runner.play_episodes("eval", 5)
    markers = [episode["obs"][0][1].max().item() for episode in episodes]
    assert markers == [0, 50, 100, 0, 50] and [len(episode["obs"]) for episode in episodes] == [3, 6, 4, 3, 6]
    assert all(len(episode["reward"]) == len(episode["obs"]) - 1 for episode in episodes)
    assert all("last_step_success" in episode["success_metrics"] for episode in episodes)
    # Each recorded observation is still its own step's (not overwritten by the other environments' later steps).
    assert all(_steps_of(episode["obs"]) == list(range(len(episode["obs"]))) for episode in episodes)
    assert runner.all_done


def test_runner_plays_rounds_of_every_environment_and_drops_the_extra_episodes():
    """As rounds of num_envs episodes did when the environments ran in lockstep: the same resets, the same RNG."""
    runner, _ = _batch_runner([2, 5, 3])
    resets = []
    reset = runner.env.reset
    runner.env.reset = lambda indices=None: resets.append(indices) or reset(indices)
    episodes = runner.play_episodes("eval", 2)
    assert [episode["obs"][0][1].max().item() for episode in episodes] == [0, 50] and resets == [None]
    assert runner.all_done


def test_runner_with_equal_episodes_plays_in_lockstep_rounds():
    runner, calls = _batch_runner([3, 3, 3])
    resets = []
    reset = runner.env.reset
    runner.env.reset = lambda indices=None: resets.append(indices) or reset(indices)
    assert len(runner.play_episodes("eval", 4)) == 4
    assert resets == [None, None] and calls == [[True] * 3, [False] * 3, [False] * 3] * 2  # Nobody idles.


def test_runner_plays_no_episode():
    runner, calls = _batch_runner([3, 3])
    assert runner.play_episodes("eval", 0) == [] and not calls and runner.all_done


def test_runner_reads_integer_dones(monkeypatch):
    runner, _ = _batch_runner([2, 8])
    step = runner.env.step
    monkeypatch.setattr(
        runner.env, "step", lambda *args: (lambda o, r, d, i: (o, r, [int(x) for x in d], i))(*step(*args))
    )
    runner.reset()
    runner.step("eval")
    runner.step("eval")
    assert runner.done.tolist() == [True, False] and runner.done.dtype == torch.bool


def test_runner_plays_episodes_of_one_step():
    runner, calls = _batch_runner([1, 1])
    episodes = runner.play_episodes("eval", 4)
    assert [len(episode["obs"]) for episode in episodes] == [2] * 4 and calls == [[True, True]] * 2


def test_runner_plays_episodes_in_batches_of_environments():
    runner = EpisodeRunner(fakes.FakeBatchEnv(3), lambda obs, **kwargs: torch.zeros(3, 2))
    episodes = runner.play_episodes("eval", 4)
    assert all(len(episode["obs"]) == 9 and len(episode["reward"]) == 8 for episode in episodes)
    assert all("last_step_success" in episode["success_metrics"] for episode in episodes)
    assert [episode["obs"][0][1].max().item() for episode in episodes] == [0, 50, 100, 0]  # Two batches of three.
    with pytest.raises(ValueError, match="single environment"):
        runner.play_episodes("eval", 1, render=lambda env: None)


# ------------------------------------------------------- a runner step in two halves (begin_step, end_step)
def _instructed_batch_runner(timings=None):
    """A runner of two fake environments with instructions (episodes of 2 and 5 steps); its policy records each call
    and acts by the step and environment, so that two runners driven alike choose alike."""
    calls = []

    def policy(obs, is_first, mode, instruction):
        calls.append((is_first.tolist(), mode, instruction.tolist()))
        steps = torch.tensor(_steps_of(obs), dtype=torch.float32)
        return torch.stack([steps / 10, -steps / 10], dim=1)

    env = fakes.FakeBatchEnv(2, episode_lengths=[2, 5], instruction={"max_length": 4})
    return EpisodeRunner(env, policy, timings), calls


def _restart_ended(runner):
    ended = runner.done.nonzero().flatten().tolist()
    if ended:
        runner.reset(ended)


def test_runner_split_step_is_a_step():
    """begin_step then end_step does what step does, through restarts of single environments."""
    whole, whole_calls = _instructed_batch_runner()
    split, split_calls = _instructed_batch_runner()
    for runner in (whole, split):
        runner.reset()
    for _ in range(12):
        for runner in (whole, split):
            _restart_ended(runner)
        expected = whole.step("train")
        sent = split.begin_step("train")
        assert split.in_flight and split.env.in_flight and sent == expected[0]
        got = split.end_step()
        assert not split.in_flight and not split.env.in_flight
        assert got[0] == expected[0] and torch.equal(got[1], expected[1]) and got[2:] == expected[2:]
        for name in ("obs", "action", "done", "is_first", "instruction"):
            assert torch.equal(getattr(split, name), getattr(whole, name)), name
    assert split_calls == whole_calls and len(split_calls) == 12
    assert {tuple(is_first) for is_first, _, _ in split_calls} >= {(True, False), (False, True), (False, False)}


def test_runner_chooses_the_actions_when_the_step_begins():
    runner, calls = _batch_runner([3, 8])
    runner.reset()
    assert runner.begin_step("eval") == [0, 1] and calls == [[True, True]]
    assert runner.is_first.tolist() == [True, True]  # Until the results are in.
    runner.end_step()
    assert calls == [[True, True]] and runner.is_first.tolist() == [False, False]


def test_runner_allows_one_step_in_flight():
    runner, calls = _batch_runner([3, 8])
    with pytest.raises(RuntimeError, match="No runner step in flight"):
        runner.end_step()
    runner.reset()
    runner.begin_step("eval")
    for request in (
        lambda: runner.begin_step("eval"),
        lambda: runner.step("eval"),
        lambda: runner.reset(),
        lambda: runner.reset([0]),
        lambda: runner.play_episodes("eval", 1),
    ):
        with pytest.raises(RuntimeError, match="A runner step is in flight"):
            request()
    assert len(calls) == 1  # The refused requests chose no actions.
    indices, obs, _, dones, _ = runner.end_step()
    assert indices == [0, 1] and _steps_of(obs) == [1, 1] and dones == [False, False]
    with pytest.raises(RuntimeError, match="No runner step in flight"):
        runner.end_step()
    assert _steps_of(runner.step("eval")[1]) == [2, 2]


def test_runner_split_step_of_some_environments():
    runner, _ = _batch_runner([1, 8])
    runner.reset()
    runner.step("eval")  # Environment 0's episode ends.
    assert runner.begin_step("eval") == [1]
    indices, obs, _, _, _ = runner.end_step()
    assert indices == [1] and obs.shape == (1, 3, 16, 16) and _steps_of(runner.obs) == [1, 2]


def test_runner_split_step_needs_an_episode_in_progress():
    runner, calls = _batch_runner([1, 1])
    with pytest.raises(RuntimeError, match="No episode in progress"):
        runner.begin_step("eval")
    assert not runner.in_flight and not calls


def test_runner_clears_its_step_when_gathering_it_fails(monkeypatch):
    runner, _ = _batch_runner([3, 8])
    runner.reset()
    runner.begin_step("eval")

    def failing_wait():
        runner.env.pending = None
        raise RuntimeError("Environment worker 1 failed")

    monkeypatch.setattr(runner.env, "step_wait", failing_wait)
    with pytest.raises(RuntimeError, match="worker 1 failed"):
        runner.end_step()
    assert not runner.in_flight and runner.done.tolist() == [False, False]


def test_runner_times_the_sent_and_awaited_halves_of_a_step():
    timings = Timings()
    runner, _ = _instructed_batch_runner(timings)
    runner.reset()
    timings.summary()
    runner.begin_step("train")
    runner.end_step()
    assert set(timings.summary()) == {"collect/action_selection", "collect/env_send", "collect/env_wait"}
    runner.begin_step("eval", phase="eval")
    runner.end_step()  # Timed under the phase its step began in.
    assert set(timings.summary()) == {"eval/action_selection", "eval/env_send", "eval/env_wait"}
    runner.step("train")  # One measure for the whole step, as before.
    assert set(timings.summary()) == {"collect/action_selection", "collect/env_step"}


def test_runner_chooses_actions_without_gradients():
    """Also when the caller trains (with gradients) between begin_step and end_step."""
    grad_enabled = []

    def policy(obs, is_first, mode):
        grad_enabled.append(torch.is_grad_enabled())
        return torch.zeros(obs.shape[0], 2)

    runner = EpisodeRunner(fakes.FakeBatchEnv(2), policy)
    runner.reset()
    with torch.enable_grad():
        runner.begin_step("train")
        runner.end_step()
        runner.step("train")
    assert grad_enabled == [False, False]


@pytest.mark.parametrize("split", [False, True], ids=["step", "begin_step"])
def test_runner_keeps_its_last_action_when_the_environments_refuse_the_new_one(split):
    actions = iter([torch.full((2, 2), 0.5), torch.zeros(3, 2)])  # The second has a row too many.
    runner = EpisodeRunner(fakes.FakeBatchEnv(2), lambda obs, is_first, mode: next(actions))
    runner.reset()
    runner.step("eval")
    with pytest.raises(ValueError, match="actions for all 2 environments"):
        runner.begin_step("eval") if split else runner.step("eval")
    assert torch.equal(runner.action, torch.full((2, 2), 0.5)) and not runner.in_flight and not runner.env.in_flight


def test_runner_abandons_a_step_in_flight():
    runner, _ = _batch_runner([3, 8, 8])
    runner.abandon_step()  # Nothing in flight: nothing to do.
    runner.reset()
    runner.step("eval")
    runner.reset([0])
    runner.begin_step("eval")
    runner.abandon_step()
    assert not runner.in_flight and not runner.env.in_flight and runner.all_done  # Every stepped episode ended.
    runner.reset()
    assert _steps_of(runner.step("eval")[1]) == [1, 1, 1]


def test_runner_abandons_a_step_whose_environments_failed(monkeypatch):
    runner, _ = _batch_runner([3, 8])
    runner.reset()
    runner.begin_step("eval")

    def failing_wait():
        runner.env.pending = None
        raise RuntimeError("Environment worker 1 failed")

    monkeypatch.setattr(runner.env, "step_wait", failing_wait)
    runner.abandon_step()  # The failure is the environments' to report: the caller's own error goes on.
    assert not runner.in_flight and runner.all_done


def _fit_three_environments(tmp_path):
    sold = make_tiny_sold(fakes.FakeBatchEnv(3), max_steps=40, save_replay_buffer=False)
    return sold, fit_sold(sold, tmp_path)


def _instructed_sold(env, **overrides):
    """A SOLD with language that records the instructions its action selection is given."""
    from sold.train_sold import SOLDModule
    from tests.conftest import tiny_sold_kwargs

    class InstructedSOLD(SOLDModule):
        def select_action(self, observation, is_first=False, mode="train", instruction=None):
            self.instructions.append(instruction.cpu().clone())
            return super().select_action(observation, is_first, mode, instruction)

    language = {"max_length": 4, "embed_dim": 6, "vocab_size": 1000}
    sold = InstructedSOLD(**tiny_sold_kwargs(env, language=language, **overrides))
    sold.instructions = []
    return sold


def _stored_instructions(buffer):
    return [buffer.ring_buffer["instruction"][start:end] for start, end in buffer.episode_boundaries]


_IDS = [[352, 646, 0, 0], [352, 12, 8, 269]]


@pytest.mark.parametrize("num_envs", [1, 2])
def test_fit_stores_each_episodes_instruction_at_every_step(tmp_path, num_envs):
    instruction = {"max_length": 4}
    env = (
        fakes.make_fake_env(instruction=instruction)
        if num_envs == 1
        else fakes.FakeBatchEnv(2, instruction=instruction)
    )
    sold = _instructed_sold(env)
    fit_sold(sold, tmp_path)
    assert sold.replay_buffer.ring_buffer["instruction"].dtype == np.int64
    episodes = _stored_instructions(sold.replay_buffer)
    assert len(episodes) >= 3
    for episode in episodes:  # Constant over each episode, its reset step included.
        assert (episode == episode[0]).all() and episode[0].tolist() in _IDS
    assert {tuple(episode[0]) for episode in episodes} == {tuple(ids) for ids in _IDS}  # Episodes change instruction.
    assert all(call.shape == (num_envs, 4) and call.tolist()[0] in _IDS for call in sold.instructions)
    if num_envs == 2:  # The environments (seeds 0 and 1) have different instructions, stored per environment.
        assert sold.instructions[0].tolist() == _IDS
        assert episodes[0][0].tolist() != episodes[1][0].tolist()  # The two environments' first stored episodes.


def test_fit_resumes_with_the_stored_instructions(tmp_path):
    env = fakes.make_fake_env(instruction={"max_length": 4})
    logger = fit_sold(_instructed_sold(env), tmp_path / "first")
    checkpoint = sorted((Path(logger.log_dir) / "checkpoints").glob("*.ckpt"))[-1]
    resumed = _instructed_sold(fakes.make_fake_env(instruction={"max_length": 4}), max_steps=60)
    fit_sold(resumed, tmp_path / "second", checkpoint=checkpoint)
    assert resumed.num_steps >= 60 and resumed.instructions
    for episode in _stored_instructions(resumed.replay_buffer):
        assert (episode == episode[0]).all() and episode[0].tolist() in _IDS


def test_a_model_without_language_rejects_instructions(tmp_path):
    with pytest.raises(ValueError, match="built without language"):
        fit_sold(make_tiny_sold(fakes.make_fake_env(instruction={"max_length": 4})), tmp_path)


def test_fit_with_several_environments(tmp_path):
    sold, logger = _fit_three_environments(tmp_path)
    assert sold.num_envs == 3 and sold.last_action.shape == (3, 2)
    # Batched steps of 3 env steps: 12 seed steps, then rounds of 6 steps until 40 is passed.
    assert sold.num_steps == 42 and sold.num_episodes == 3 and sold.update_carry == 0
    buffer = sold.replay_buffer
    assert buffer.num_episodes == 3 and buffer.episode_lengths == [9, 9, 9]
    obs = buffer.ring_buffer["obs"]
    markers = [set(obs[start:end, 1].reshape(end - start, -1).max(1)) for start, end in buffer.episode_boundaries]
    assert markers == [{0}, {50}, {100}]  # Each stored episode comes from one environment.
    records = read_metrics(logger.log_dir)
    # Evaluations at the resets after crossing steps 0 and 20 (env step 24), each with a checkpoint.
    assert [record["step"] for record in records if "eval/episode_return" in record] == [0, 24]
    assert sorted(path.name.split("-eval")[0] for path in (Path(logger.log_dir) / "checkpoints").glob("*.ckpt")) == [
        "sold-steps=0-episode=0",
        "sold-steps=24-episode=3",
    ]
    assert [record["step"] for record in records if "train/episode_return" in record] == [24]  # Mean of the three.


def test_checkpoints_resume_with_another_number_of_environments(tmp_path):
    _, logger = _fit_three_environments(tmp_path / "three")
    checkpoint = sorted((Path(logger.log_dir) / "checkpoints").glob("*.ckpt"))[-1]
    single = make_tiny_sold(max_steps=40)
    fit_sold(single, tmp_path / "one", checkpoint=checkpoint)
    assert single.num_steps == 44 and single.num_episodes >= 3  # Rounds of 5 steps from step 24.


# ----------------------------------------------------------------------- independent episode ends
def _stored_episodes(buffer):
    """Each stored episode's environment marker and steps (from the fake observations' green and blue channels)."""
    obs = buffer.ring_buffer["obs"]
    return [
        (
            set(obs[start:end, 1].reshape(end - start, -1).max(1)),
            list(obs[start:end, 2].reshape(end - start, -1).max(1) // 20),
        )
        for start, end in buffer.episode_boundaries
    ]


@pytest.fixture(scope="module")
def staggered(tmp_path_factory):
    """Two environments with episodes of 4 and 8 steps (5 and 9 observations, both at least sequence_length=5)."""
    tmp_path = tmp_path_factory.mktemp("staggered")
    evaluations = []
    # A copy of the buffer per checkpoint: the live buffer goes on growing after it.
    sold = make_tiny_sold(fakes.FakeBatchEnv(2, episode_lengths=[4, 8]), max_steps=40, save_replay_buffer=True)
    eval_loop = sold.eval_loop

    def recording_eval_loop():
        evaluations.append((sold.num_steps, sold.runner.all_done, dict(sold.replay_buffer.current_episodes)))
        eval_loop()

    sold.eval_loop = recording_eval_loop
    logger = fit_sold(sold, tmp_path)
    return sold, Path(logger.log_dir), evaluations


def test_fit_restarts_each_environment_when_its_episode_ends(staggered):
    """Environment 0 restarts at steps 8 and 36 while environment 1 goes on; a reset of both follows at 16 (both end
    together) and at 28 (after the evaluation due at 20 waited for both episodes to end). Steps count each environment
    stepped: 2 per step, 1 while only environment 1 finishes its episode before the evaluation (24 to 28)."""
    sold, log_dir, _ = staggered
    assert sold.num_steps == 44 and sold.num_episodes == 6
    records = read_metrics(log_dir)
    # Logged when both restart, not when one does (at 8 and 36): as often as rounds of 2 episodes.
    resets = [(r["step"], r["train/num_episodes"]) for r in records if "train/num_episodes" in r]
    assert resets == [(0, 0), (16, 3), (28, 5)]
    assert [r["step"] for r in records if "train/episode_return" in r] == [16, 28]  # Means of 3 and 2 returns.
    keys = set().union(*records)
    assert {"timing/replay_buffer/add_step_ms", "timing/replay_buffer/add_first_step_ms"} <= keys


def test_fit_stores_each_environments_whole_episodes(staggered):
    sold, _, _ = staggered
    buffer = sold.replay_buffer
    # Stored as they end: at steps 8, 16 (both), 24, 28, 36 and 44 (both, awaiting the reset that counts them).
    assert buffer.episode_lengths == [5, 5, 9, 5, 9, 5, 5, 9] and buffer.info.num_skipped_episodes == 0
    episodes = _stored_episodes(buffer)
    assert [marker for marker, _ in episodes] == [{0}, {0}, {50}, {0}, {50}, {0}, {0}, {50}]
    assert all(steps == list(range(len(steps))) for _, steps in episodes)  # Contiguous, from each reset on.
    for start, end in buffer.episode_boundaries:  # Only each episode's first step has no action and reward.
        assert (
            np.isnan(buffer.ring_buffer["reward"][start])
            and not np.isnan(buffer.ring_buffer["reward"][start + 1 : end]).any()
        )
        assert (
            np.isnan(buffer.ring_buffer["action"][start]).all()
            and not np.isnan(buffer.ring_buffer["action"][start + 1 : end]).any()
        )


def test_fit_evaluates_once_every_episode_has_ended(staggered):
    _, log_dir, evaluations = staggered
    assert evaluations == [(0, True, {}), (28, True, {})]  # Nothing in progress: no partial episode is lost.
    checkpoints = sorted(path.name.split("-eval")[0] for path in (log_dir / "checkpoints").glob("*.ckpt"))
    assert checkpoints == ["sold-steps=0-episode=0", "sold-steps=28-episode=5"]


def test_fit_resumes_the_checkpoint_of_staggered_episodes(staggered, tmp_path):
    _, log_dir, _ = staggered
    checkpoint = sorted((log_dir / "checkpoints").glob("sold-steps=28*.ckpt"))[0]
    resumed = make_tiny_sold(fakes.FakeBatchEnv(2, episode_lengths=[4, 8]), max_steps=40)
    fit_sold(resumed, tmp_path, checkpoint=checkpoint)
    # Rounds of updates now start at step 28: collection stops at 40 instead of 44.
    assert resumed.num_steps == 40 and resumed.num_episodes == 6
    assert resumed.replay_buffer.episode_lengths == [5, 5, 9, 5, 9, 5]


def test_fit_skips_short_episodes_of_some_environments(tmp_path, buffer_warnings):
    """Episodes of 3 and 2 steps (4 and 3 observations) are too short for sequence_length=5; those of 8 are kept."""
    sold, logger = _fit(tmp_path, env=fakes.FakeBatchEnv(3, episode_lengths=[3, 8, 2]), max_steps=40)
    assert any("not stored" in message for message in buffer_warnings)
    buffer = sold.replay_buffer
    assert [marker for marker, _ in _stored_episodes(buffer)] == [
        {50}
    ] * buffer.num_episodes and buffer.num_episodes >= 2
    finished = buffer.num_episodes + buffer.info.num_skipped_episodes
    assert sold.num_episodes <= finished <= sold.num_episodes + 3  # Episodes that ended at the last step await a reset.
    assert buffer.info.num_skipped_episodes > 2 * buffer.num_episodes  # Environments 0 and 2 restart far more often.
    assert any("train/dynamics_loss" in record for record in read_metrics(logger.log_dir))


def test_fit_with_every_environments_episodes_too_short_stores_and_learns_nothing(tmp_path, buffer_warnings):
    sold, logger = _fit(tmp_path, env=fakes.FakeBatchEnv(2, episode_lengths=[2, 3]), max_steps=30)
    assert any("not stored" in message for message in buffer_warnings)
    assert sold.replay_buffer.num_episodes == 0 and sold.replay_buffer.info.num_skipped_episodes >= 10
    assert sold.num_steps >= 30 and not any("train/dynamics_loss" in record for record in read_metrics(logger.log_dir))


def test_fit_warns_when_waiting_for_the_episodes_to_end_skips_an_evaluation(tmp_path, caplog):
    """Evaluation is due at step 4, when environment 0's 2-step episode ends; environment 1 ends its 8-step episode at
    step 10, past the next multiple of eval_freq=4 (8)."""
    with caplog.at_level(logging.WARNING, logger="sold.utils.training"):
        sold, logger = _fit(tmp_path, env=fakes.FakeBatchEnv(2, episode_lengths=[2, 8]), eval_freq=4, max_steps=20)
    assert "The evaluation due at step 4 runs at step 10, once every episode has ended: 1 later" in caplog.text
    evaluations = [r["step"] for r in read_metrics(logger.log_dir) if "eval/episode_return" in r]
    assert evaluations[:2] == [0, 10]


def test_fit_with_episodes_of_one_step(tmp_path, buffer_warnings):
    sold, _ = _fit(tmp_path, env=fakes.FakeBatchEnv(2, episode_lengths=[1, 8]), max_steps=20)
    assert any("not stored" in message for message in buffer_warnings)
    assert all(marker == {50} for marker, _ in _stored_episodes(sold.replay_buffer))
    assert sold.replay_buffer.num_episodes >= 1 and sold.replay_buffer.info.num_skipped_episodes >= 8


# ----------------------------------------------------------------------------- checkpoints
def test_load_counters(tiny_sold):
    tiny_sold.load_counters({"num_steps": 300, "num_episodes": 12})
    assert (tiny_sold.num_steps, tiny_sold.num_episodes) == (300, 11)


def _resume_checkpoint(tiny_sold, **extra):
    return {"state_dict": tiny_sold.state_dict(), "optimizer_states": [], "num_steps": 5, "num_episodes": 1, **extra}


@pytest.mark.parametrize(
    "saved_keywords, run_squash_mean, warns",
    [({}, True, True), ({"squash_mean": True}, True, False), ({"squash_mean": True}, False, True), ({}, False, False)],
)
def test_restore_warns_when_the_actor_squashes_its_mean_otherwise(tiny_sold, saved_keywords, run_squash_mean, warns):
    """BUGS_AND_PITFALLS.md #28: restoring warns when squash_mean differs from the checkpoint's (missing: False)."""
    tiny_sold.optimizers = tiny_sold.configure_optimizers()
    tiny_sold.actor.squash_mean = run_squash_mean
    actor = functools.partial(dict, **saved_keywords)  # Only its keywords are read.
    checkpoint = _resume_checkpoint(
        tiny_sold,
        optimizer_states=[optimizer.state_dict() for optimizer in tiny_sold.optimizers],
        hyper_parameters={"actor": actor},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tiny_sold.restore(checkpoint)
    assert any("squash_mean" in str(warning.message) for warning in caught) == warns


def test_restore_rejects_too_many_optimizer_states(tiny_sold):
    tiny_sold.optimizers = tiny_sold.configure_optimizers()
    states = [optimizer.state_dict() for optimizer in tiny_sold.optimizers] * 2
    with pytest.raises(ValueError, match="8 optimizer states for 4 optimizers"):
        tiny_sold.restore(_resume_checkpoint(tiny_sold, optimizer_states=states))


def test_restore_starts_missing_optimizers_fresh_with_a_warning(tiny_sold):
    # Checkpoints of fine-tuning runs saved before BUGS_AND_PITFALLS.md #17 was fixed lack the autoencoder's state.
    tiny_sold.optimizers = tiny_sold.configure_optimizers()
    for optimizer in tiny_sold.optimizers:
        for group in optimizer.param_groups:
            group["lr"] = 0.5
    states = [optimizer.state_dict() for optimizer in tiny_sold.optimizers[:3]]
    for optimizer in tiny_sold.optimizers:
        for group in optimizer.param_groups:
            group["lr"] = 0.25
    tiny_sold.num_updates_this_run = 5
    with pytest.warns(UserWarning, match="3 optimizer states for 4 optimizers: the last 1 start fresh"):
        tiny_sold.restore(_resume_checkpoint(tiny_sold, optimizer_states=states))
    assert tiny_sold.num_updates_this_run == 0  # Warmups start again.
    # The run's learning rate wins over the checkpoint's; a fresh optimizer has no state.
    assert all(group["lr"] == 0.25 for optimizer in tiny_sold.optimizers for group in optimizer.param_groups)
    assert tiny_sold.optimizers[-1].state_dict()["state"] == {}


def test_restore_without_replay_buffer(tiny_sold, tmp_path):
    tiny_sold.restore(_resume_checkpoint(tiny_sold))
    assert (tiny_sold.num_steps, tiny_sold.num_episodes) == (5, 0)
    with pytest.warns(UserWarning, match="no longer exists: resuming with an empty one"):
        tiny_sold.restore(_resume_checkpoint(tiny_sold, replay_buffer_path=tmp_path / "gone"))
    assert tiny_sold.replay_buffer is None


def _saved_buffer(tmp_path, num_episodes=1, capacity=20):
    """A buffer at tmp_path/saved holding num_episodes episodes of 5 steps, its bookkeeping.pt up to date."""
    saved = RingBufferDataset(capacity, 2, 3, save_path=str(tmp_path / "saved"))
    for index in range(num_episodes):
        add_episode(saved, make_episode(5, start=10 * index))
    saved.save_bookkeeping()
    return saved


def _buffer_checkpoint(tiny_sold, saved, **extra):
    return _resume_checkpoint(
        tiny_sold,
        replay_buffer_path=Path(saved.save_path),
        replay_buffer_capacity=saved.capacity,
        replay_buffer_info=copy.deepcopy(saved.info),
        replay_buffer_head=saved.head,
        replay_buffer_tail=saved.tail,
        replay_buffer_episode_boundaries=deque(saved.episode_boundaries),
        **extra,
    )


def test_restore_rejects_buffer_without_fields(tiny_sold, tmp_path):
    from sold.data.info import EpisodeDatasetInfo

    tiny_sold.replay_buffer = RingBufferDataset(20, 2, 3, save_path=str(tmp_path / "run"))
    checkpoint = _resume_checkpoint(
        tiny_sold,
        replay_buffer_path=tmp_path,
        replay_buffer_capacity=20,
        replay_buffer_info=EpisodeDatasetInfo(num_episodes=1),
        replay_buffer_head=0,
        replay_buffer_tail=0,
        replay_buffer_episode_boundaries=deque(),
    )
    with pytest.raises(ValueError, match="without fields"):
        tiny_sold.restore(checkpoint)


def test_restore_rejects_a_different_buffer_capacity(tiny_sold, tmp_path):
    tiny_sold.replay_buffer = RingBufferDataset(30, 2, 3, save_path=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="holds 20 steps, but this run's buffer_capacity is 30"):
        tiny_sold.restore(_buffer_checkpoint(tiny_sold, _saved_buffer(tmp_path)))


def test_restore_skips_an_empty_saved_buffer(tiny_sold, tmp_path):
    saved = _saved_buffer(tmp_path, num_episodes=0)  # As the checkpoint of step 0 describes it.
    tiny_sold.replay_buffer = RingBufferDataset(20, 2, 3, save_path=str(tmp_path / "run"))
    tiny_sold.restore(_buffer_checkpoint(tiny_sold, saved))
    assert tiny_sold.replay_buffer.is_empty and tiny_sold.replay_buffer.fields is None


def test_restore_keeps_the_skipped_episodes_of_a_buffer_with_none_stored(tiny_sold, tmp_path):
    saved = _saved_buffer(tmp_path, num_episodes=0)
    saved.info.num_skipped_episodes = 6
    saved.save_bookkeeping()
    tiny_sold.replay_buffer = RingBufferDataset(20, 2, 3, save_path=str(tmp_path / "run"))
    tiny_sold.restore(_buffer_checkpoint(tiny_sold, saved))
    assert tiny_sold.replay_buffer.is_empty and tiny_sold.replay_buffer.info.num_skipped_episodes == 6


# BUGS_AND_PITFALLS.md #4 (fixed).
def test_resuming_restores_the_saved_replay_buffer(tiny_sold, tmp_path, caplog):
    saved = _saved_buffer(tmp_path)
    tiny_sold.replay_buffer = RingBufferDataset(20, 2, 3, save_path=str(tmp_path / "run"))
    with caplog.at_level(logging.INFO, logger="sold.utils.training"):
        tiny_sold.restore(_buffer_checkpoint(tiny_sold, saved))
    assert tiny_sold.replay_buffer.num_episodes == 1 and tiny_sold.replay_buffer.tail == 5
    assert np.array_equal(tiny_sold.replay_buffer.ring_buffer["obs"], saved.ring_buffer["obs"])
    assert f"Restored 1 episodes (5 steps) of the replay buffer from {saved.save_path}, described by" in caplog.text


def test_restore_prefers_the_buffers_bookkeeping_file_to_the_checkpoint(tiny_sold, tmp_path, caplog):
    saved = _saved_buffer(tmp_path)
    checkpoint = _buffer_checkpoint(tiny_sold, saved)  # Describes one episode; the run then stores a second one.
    add_episode(saved, make_episode(5, start=10))
    saved.save_bookkeeping()
    tiny_sold.replay_buffer = RingBufferDataset(20, 2, 3, save_path=str(tmp_path / "run"))
    with caplog.at_level(logging.INFO, logger="sold.utils.training"):
        tiny_sold.restore(checkpoint)
    assert tiny_sold.replay_buffer.num_episodes == 2 and tiny_sold.replay_buffer.tail == 10
    assert f"described by {saved.save_path}/bookkeeping.pt" in caplog.text


def test_restore_falls_back_to_the_checkpoints_bookkeeping(tiny_sold, tmp_path, caplog):
    """Checkpoints from before bookkeeping.pt existed still resume."""
    saved = _saved_buffer(tmp_path)
    checkpoint = _buffer_checkpoint(tiny_sold, saved)
    add_episode(saved, make_episode(5, start=10))
    os.remove(Path(saved.save_path, "bookkeeping.pt"))
    tiny_sold.replay_buffer = RingBufferDataset(20, 2, 3, save_path=str(tmp_path / "run"))
    with caplog.at_level(logging.INFO, logger="sold.utils.training"):
        tiny_sold.restore(checkpoint)
    assert tiny_sold.replay_buffer.num_episodes == 1 and tiny_sold.replay_buffer.tail == 5
    assert "described by the checkpoint" in caplog.text


def test_replay_buffer_checkpoint_points_to_the_live_buffer(tiny_sold, tmp_path):
    tiny_sold.logger = SimpleNamespace(log_dir=str(tmp_path))
    tiny_sold.replay_buffer = RingBufferDataset(20, 2, 3, save_path=str(tmp_path / "live"))  # Empty, no files yet.
    checkpoint = tiny_sold.replay_buffer_checkpoint()
    assert checkpoint["replay_buffer_path"] == (tmp_path / "live").resolve()
    assert os.listdir(tmp_path / "live") == ["bookkeeping.pt"] and not (tmp_path / "checkpoints").exists()
    assert checkpoint["replay_buffer_capacity"] == 20 and checkpoint["replay_buffer_info"].is_empty
    assert RingBufferDataset.load_bookkeeping(checkpoint["replay_buffer_path"])["info"].is_empty


def test_checkpoints_dir_is_created_under_log_dir(tiny_sold, tmp_path):
    tiny_sold.logger = SimpleNamespace(log_dir=str(tmp_path))
    assert tiny_sold.checkpoints_dir == tmp_path / "checkpoints" and (tmp_path / "checkpoints").is_dir()


# BUGS_AND_PITFALLS.md #5 (fixed): the previous copy is removed even where text order would put it last.
def test_replay_buffer_checkpoint_replaces_the_previous_copy(tiny_sold, tmp_path):
    live = tmp_path / "live"
    live.mkdir()
    (live / "obs.dat").write_bytes(b"new")
    (tmp_path / "checkpoints" / "replay_buffer-steps=9000-episode=180").mkdir(parents=True)
    tiny_sold.logger = SimpleNamespace(log_dir=str(tmp_path))
    tiny_sold.replay_buffer = SimpleNamespace(
        save_path=str(live),
        capacity=1,
        info=None,
        head=0,
        tail=0,
        episode_boundaries=[],
        save_bookkeeping=lambda: None,
    )
    tiny_sold.save_replay_buffer = True
    tiny_sold.num_steps, tiny_sold.num_episodes = 10500, 210
    checkpoint = tiny_sold.replay_buffer_checkpoint()
    assert [p.name for p in (tmp_path / "checkpoints").iterdir()] == ["replay_buffer-steps=10500-episode=210"]
    assert (checkpoint["replay_buffer_path"] / "obs.dat").read_bytes() == b"new"
    assert checkpoint["replay_buffer_capacity"] == 1


# BUGS_AND_PITFALLS.md #6 (fixed).
def test_latest_checkpoint_loads_without_training_state(fitted):
    from sold.train_sold import SOLDModule

    _, log_dir = fitted
    checkpoints_dir = log_dir / "checkpoints"
    assert list(checkpoints_dir.glob("replay_buffer-*")), "precondition: the replay buffer copy exists"
    latest = sorted(checkpoints_dir.glob("*.ckpt"))[-1]
    loaded = SOLDModule.load(latest, env=fakes.make_fake_env(), max_steps=99)  # As evaluate_sold.py does.
    assert loaded.num_steps == torch.load(latest, weights_only=False)["num_steps"]
    assert loaded.max_steps == 99 and loaded.replay_buffer is None and loaded.optimizers == []


def test_evaluation_logs_the_success_metrics_of_its_episodes(monkeypatch, tmp_path):
    """Evaluation episodes (their success metrics made up here: 2 of them) give eval/<metric>, each the mean over the
    episodes that have it; the module's success_last_n is the window."""
    play_episodes, windows = EpisodeRunner.play_episodes, []
    made_up_metrics = [
        dict(last_step_success=1.0, mean_success=2 / 8, last_n_mean_success=0.2, max_success=1.0),
        dict(mean_success=6 / 8, last_n_mean_success=1.0, max_success=1.0),  # Its last step reported none.
    ]

    def made_up(self, mode, num_episodes, render=None, success_last_n=5):
        episodes = play_episodes(self, mode, num_episodes, render, success_last_n)
        if mode == "eval":
            windows.append(success_last_n)
            for episode, metrics in zip(episodes, made_up_metrics):
                episode["success_metrics"] = metrics
        return episodes

    monkeypatch.setattr(EpisodeRunner, "play_episodes", made_up)
    sold = make_tiny_sold(max_steps=20, success_last_n=3)
    logger = fit_sold(sold, tmp_path)
    records = [record for record in read_metrics(logger.log_dir) if "eval/mean_success" in record]
    assert records and set(windows) == {3}
    for record in records:
        assert record["eval/last_step_success"] == 1.0 and record["eval/mean_success"] == pytest.approx(0.5)
        assert record["eval/last_n_mean_success"] == pytest.approx(0.6) and record["eval/max_success"] == 1.0


@pytest.mark.parametrize("success_last_n", [0, -1])
def test_the_success_window_has_at_least_one_step(success_last_n):
    with pytest.raises(ValueError, match="last_n"):
        make_tiny_sold(success_last_n=success_last_n)


def test_the_success_window_is_a_hyperparameter(tmp_path):
    from sold.train_sold import SOLDModule

    sold = make_tiny_sold(max_steps=10, success_last_n=3)  # The seed steps; the step-0 evaluation saves a checkpoint.
    assert sold.success_last_n == 3 and sold.hparams["success_last_n"] == 3
    path = next(Path(fit_sold(sold, tmp_path).log_dir).glob("checkpoints/*.ckpt"))
    assert SOLDModule.load(path, env=fakes.make_fake_env()).success_last_n == 3
    checkpoint = torch.load(path, weights_only=False)
    del checkpoint["hyper_parameters"]["success_last_n"]  # As in checkpoints of earlier versions.
    torch.save(checkpoint, path)
    assert SOLDModule.load(path, env=fakes.make_fake_env()).success_last_n == 5


def test_squash_mean_is_saved_with_the_actor(tmp_path):
    """BUGS_AND_PITFALLS.md #28: the actor's squash_mean is in the checkpoint's actor; checkpoints saved before it
    existed rebuild the actor with the clamp."""
    from sold.train_sold import SOLDModule
    from tests.conftest import tiny_sold_kwargs

    actor = functools.partial(tiny_sold_kwargs(fakes.make_fake_env())["actor"], squash_mean=True)
    path = next(Path(fit_sold(make_tiny_sold(max_steps=10, actor=actor), tmp_path).log_dir).glob("checkpoints/*.ckpt"))
    assert SOLDModule.load(path, env=fakes.make_fake_env()).actor.squash_mean is True
    checkpoint = torch.load(path, weights_only=False)
    actor = checkpoint["hyper_parameters"]["actor"]
    keywords = {key: value for key, value in actor.keywords.items() if key != "squash_mean"}
    checkpoint["hyper_parameters"]["actor"] = functools.partial(actor.func, *actor.args, **keywords)  # As earlier.
    torch.save(checkpoint, path)
    assert SOLDModule.load(path, env=fakes.make_fake_env()).actor.squash_mean is False


# ------------------------------------------------------------------------- training success statistics
def _succeeding_early_and_at_step_8(original_step):
    """A FakePixelEnv step whose success depends only on the episode's step t: at steps 1 and 2, and at step 8."""

    def step(self, action):
        obs, reward, done, info = original_step(self, action)
        return obs, reward, done, info | {"success": self.t <= 2 or self.t == 8}

    return step


def _fit_staggered_successes(tmp_path, **overrides):
    """The staggered episodes (environments of 4 and 8 steps) with _succeeding_early_and_at_step_8: the records."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fakes.FakePixelEnv, "step", _succeeding_early_and_at_step_8(fakes.FakePixelEnv.step))
        sold = make_tiny_sold(fakes.FakeBatchEnv(2, episode_lengths=[4, 8]), max_steps=40, **overrides)
        logger = fit_sold(sold, tmp_path)
    return read_metrics(logger.log_dir)


@pytest.fixture(scope="module")
def staggered_successes(tmp_path_factory):
    return _fit_staggered_successes(tmp_path_factory.mktemp("staggered_successes"))


def test_training_logs_the_success_of_the_episodes_ended_since_the_last_log(staggered_successes):
    """Logged with the returns, at steps 16 (3 episodes: environment 0's of 4 steps, twice, and 1's of 8) and 28
    (environment 0's and 1's). A 4-step episode succeeds at 2 of its steps, not at its last (its whole episode is
    shorter than the window of 5: last_n_mean_success 2/4, its own, as environment 0 restarts alone); an 8-step one
    at 3, including its last (1 of its last 5)."""
    records = {r["step"]: r for r in staggered_successes if "train/episode_return" in r}
    assert sorted(records) == [16, 28]
    assert records[16]["train/last_step_success"] == pytest.approx(1 / 3)
    assert records[16]["train/mean_success"] == pytest.approx((2 / 4 + 2 / 4 + 3 / 8) / 3)
    assert records[16]["train/last_n_mean_success"] == pytest.approx((2 / 4 + 2 / 4 + 1 / 5) / 3)
    assert records[28]["train/last_step_success"] == pytest.approx(1 / 2)
    assert records[28]["train/mean_success"] == pytest.approx((2 / 4 + 3 / 8) / 2)
    assert records[28]["train/last_n_mean_success"] == pytest.approx((2 / 4 + 1 / 5) / 2)
    assert all(record["train/max_success"] == 1.0 for record in records.values())
    # Only with the returns: about every num_envs episodes.
    assert not any(
        f"train/{name}" in r and "train/episode_return" not in r
        for r in staggered_successes
        for name in SUCCESS_METRICS
    )


def test_training_success_is_the_same_with_and_without_async_updates(staggered_successes, tmp_path):
    def success(records):
        return {
            r["step"]: {k: r[k] for k in r if k.split("/")[-1] in SUCCESS_METRICS}
            for r in records
            if "train/episode_return" in r
        }

    assert success(_fit_staggered_successes(tmp_path, async_updates=False)) == success(staggered_successes)


def test_training_success_of_lockstep_episodes(monkeypatch, tmp_path):
    monkeypatch.setattr(fakes.FakePixelEnv, "step", _succeeding_early_and_at_step_8(fakes.FakePixelEnv.step))
    sold = make_tiny_sold(max_steps=40, success_last_n=2)
    # Left over from an earlier fit of the module (episodes after its last log): not this run's.
    sold.finished_returns = [torch.tensor(-9.0)]
    sold.finished_successes = [dict(mean_success=0.0, last_n_mean_success=0.0, max_success=0.0)]
    logger = fit_sold(sold, tmp_path)
    records = [r for r in read_metrics(logger.log_dir) if "train/episode_return" in r]
    # 8-step episodes: successful at steps 1, 2 and 8; the window of 2 holds steps 7 and 8.
    assert records and all(r["train/last_step_success"] == 1.0 for r in records)
    assert all(r["train/mean_success"] == pytest.approx(3 / 8) for r in records)
    assert all(r["train/last_n_mean_success"] == 0.5 and r["train/max_success"] == 1.0 for r in records)


def test_training_without_success_info_logs_no_success(monkeypatch, tmp_path):
    original_step = fakes.FakePixelEnv.step
    monkeypatch.setattr(fakes.FakePixelEnv, "step", lambda self, action: original_step(self, action)[:3] + ({},))
    logger = fit_sold(make_tiny_sold(max_steps=30), tmp_path)
    keys = set().union(*read_metrics(logger.log_dir))
    assert "train/episode_return" in keys and "eval/episode_return" in keys
    assert not {f"{phase}/{name}" for phase in ["train", "eval"] for name in SUCCESS_METRICS} & keys
