"""utils/training.py: updates run while the environments step (async_updates, collect_while_updating)."""

import functools
from pathlib import Path
import pytest
from sold.envs.vector import VectorEnv
from sold.utils.training import OnlineModule
from tests import fakes
from tests.conftest import fit_sold, make_tiny_sold, read_metrics
import time
import torch
from torch import nn
from types import SimpleNamespace


class CountingModule(OnlineModule):
    """A minimal OnlineModule: zero actions, and updates that take an SGD step of a linear map and record when they
    ran (num_steps, a step in flight, gradients on, visualize, updates still owed)."""

    GRADIENT_NORMS = ("net",)

    def __init__(self, env, **overrides):
        settings = dict(
            max_steps=60,
            num_seed=10,
            update_freq=5,
            num_updates=2,
            eval_freq=20,
            num_eval_episodes=2,
            batch_size=2,
            sequence_length=3,
            buffer_capacity=1000,
            save_replay_buffer=False,
        )
        super().__init__(env, **(settings | overrides))
        self.net = nn.Linear(2, 1)
        self.updates: list[dict] = []
        self.fail_at_update: int | None = None
        self.output_memory = torch.zeros(())

    def select_action(self, obs, is_first=False, mode="train", instruction=None):
        return torch.zeros(obs.shape[0], 2)

    def training_step(self, batch, visualize=False):
        if self.fail_at_update == len(self.updates):
            raise RuntimeError("update failed")
        self.updates.append(
            {
                "num_steps": self.num_steps,
                "in_flight": self.runner.in_flight,
                "grad": torch.is_grad_enabled(),
                "visualize": visualize,
                "owed": self.owed_updates,
            }
        )
        loss = (self.net(batch["action"].nan_to_num()) - 1).pow(2).mean()
        self.optimizers[0].zero_grad()
        loss.backward()
        self.optimizers[0].step()
        # Reused like CUDA-graph memory: each update overwrites the tensor it returned before.
        self.output_memory.copy_(loss.detach())
        return {"net_loss": self.output_memory, "frames": torch.zeros(4, 3, 16, 16)}

    def configure_optimizers(self):
        return [torch.optim.SGD(self.net.parameters(), lr=0.1)]


ENVS = {
    "single": lambda: fakes.make_fake_env(),  # 8-step episodes, in the main process (SingleEnv).
    "two_staggered": lambda: fakes.FakeBatchEnv(2, episode_lengths=[4, 7]),
    "three_staggered": lambda: fakes.FakeBatchEnv(3, episode_lengths=[3, 8, 5]),
}


def _recorded_fit(tmp_path, env, **overrides):
    """Fit a CountingModule, recording the steps at which the asynchronous rounds start, the updates owed after each
    collect_step and at each evaluation."""
    module = CountingModule(env, **overrides)
    module.block_starts, module.owed_after_steps, module.owed_at_evaluations, module.updates_at_evaluations = (
        [],
        [],
        [],
        [],
    )
    collect_while_updating, collect_step, eval_loop = (
        module.collect_while_updating,
        module.collect_step,
        module.eval_loop,
    )

    def recording_collect_while_updating(num_steps):
        module.block_starts.append(module.num_steps)
        return collect_while_updating(num_steps)

    def recording_collect_step():
        collect_step()
        module.owed_after_steps.append(module.owed_updates)

    def recording_eval_loop():
        module.owed_at_evaluations.append(module.owed_updates)
        module.updates_at_evaluations.append(len(module.updates))
        eval_loop()

    module.collect_while_updating = recording_collect_while_updating
    module.collect_step = recording_collect_step
    module.eval_loop = recording_eval_loop
    logger = fit_sold(module, tmp_path)
    return module, read_metrics(logger.log_dir)


# ------------------------------------------------------------------------------------------ the updates per step
@pytest.mark.parametrize("env_name", ENVS)
@pytest.mark.parametrize("update_freq, num_updates", [(5, 2), (7, 1), (4, 3)])
@pytest.mark.parametrize("num_seed, max_steps", [(10, 47), (16, 60)])
def test_async_updates_make_as_many_updates_as_the_synchronous_rounds(
    tmp_path, env_name, update_freq, num_updates, num_seed, max_steps
):
    """With sequences in the replay buffer from the seed steps on, the same updates over the same steps; each runs
    after the step that earned it, and none waits for more than the step after."""
    settings = dict(update_freq=update_freq, num_updates=num_updates, num_seed=num_seed, max_steps=max_steps)
    synchronous, _ = _recorded_fit(tmp_path / "sync", ENVS[env_name](), async_updates=False, **settings)
    asynchronous, _ = _recorded_fit(tmp_path / "async", ENVS[env_name](), async_updates=True, **settings)
    assert asynchronous.num_steps == synchronous.num_steps and asynchronous.num_episodes == synchronous.num_episodes
    assert asynchronous.num_updates_this_run == synchronous.num_updates_this_run == len(asynchronous.updates)
    assert asynchronous.owed_updates == 0 and asynchronous.update_carry == synchronous.update_carry

    # Never early: the k-th update (after the step-0 one) runs once the steps since the first round earned k.
    first = asynchronous.block_starts[0]
    for k, update in enumerate(asynchronous.updates[1:], start=1):
        assert k <= (update["num_steps"] - first) * num_updates // update_freq
    # Never late: after every step only the updates that step earned are owed.
    num_envs = asynchronous.num_envs
    assert max(asynchronous.owed_after_steps) <= -(-num_envs * num_updates // update_freq)
    assert asynchronous.owed_at_evaluations and set(asynchronous.owed_at_evaluations) == {0}


def test_async_updates_run_while_the_environments_step_with_gradients(tmp_path):
    synchronous, _ = _recorded_fit(
        tmp_path / "sync", fakes.FakeBatchEnv(2, episode_lengths=[4, 7]), async_updates=False
    )
    asynchronous, _ = _recorded_fit(
        tmp_path / "async", fakes.FakeBatchEnv(2, episode_lengths=[4, 7]), async_updates=True
    )
    assert all(update["grad"] for update in synchronous.updates + asynchronous.updates)
    assert not any(update["in_flight"] for update in synchronous.updates)
    during_steps = [update for update in asynchronous.updates if update["in_flight"]]
    # All but the step-0 update and those run before an evaluation or at the end, with no step in flight.
    assert len(during_steps) >= len(asynchronous.updates) // 2
    weight = CountingModule(fakes.FakeBatchEnv(2)).net.weight
    assert not torch.equal(asynchronous.net.weight, weight)  # The updates changed the parameters.


def test_async_updates_visualize_the_first_update_after_an_evaluation(tmp_path):
    for async_updates in (False, True):
        module, _ = _recorded_fit(tmp_path / str(async_updates), fakes.make_fake_env(), async_updates=async_updates)
        visualized = [index for index, update in enumerate(module.updates) if update["visualize"]]
        firsts_after = [count for count in module.updates_at_evaluations if count < len(module.updates)]
        assert visualized == firsts_after and len(visualized) >= 2


def test_async_updates_log_a_round_per_update_freq_steps(tmp_path):
    synchronous, sync_records = _recorded_fit(tmp_path / "sync", fakes.make_fake_env(), async_updates=False)
    asynchronous, async_records = _recorded_fit(tmp_path / "async", fakes.make_fake_env(), async_updates=True)

    def rounds(records):
        return [record for record in records if "train/net_loss" in record]

    sync_steps, async_steps = [r["step"] for r in rounds(sync_records)], [r["step"] for r in rounds(async_records)]
    # The same round ends (the first round's updates run in the second), the last with every update owed.
    assert set(async_steps) <= set(sync_steps) and len(async_steps) >= len(sync_steps) - 1
    assert async_steps[-1] == asynchronous.num_steps and len(set(async_steps)) == len(async_steps)
    assert all(record["timing/env_steps_per_second"] > 0 for record in rounds(async_records))
    for module, records in ((synchronous, sync_records), (asynchronous, async_records)):
        counts = [record["train/updates_this_run"] for record in rounds(records)]
        assert counts == sorted(counts) and counts[-1] == module.num_updates_this_run
    # The first round also times the seed steps, taken whole.
    later = set().union(*rounds(async_records)[1:])
    assert {"timing/collect/env_send_ms", "timing/collect/env_wait_ms"} <= later
    assert "timing/collect/env_step_ms" not in later
    assert "timing/collect/env_step_ms" in set().union(*rounds(sync_records)[1:])


def test_async_rounds_log_the_losses_of_their_last_update_as_it_returned_them(tmp_path):
    """Not the tensor a later update overwrote (as CUDA-graph replays do), and only the losses."""
    module = CountingModule(fakes.make_fake_env(), async_updates=True)
    losses = []
    run_updates = module.run_updates

    def recording_run_updates(num_updates):
        outputs = run_updates(num_updates)
        losses.append(None if outputs is None else outputs["net_loss"].item())
        return outputs

    module.run_updates = recording_run_updates
    log_round = module.log_round
    logged = []
    module.log_round = lambda metrics: logged.append(dict(metrics)) or log_round(metrics)
    fit_sold(module, tmp_path)
    assert len(logged) >= 3 and all(set(metrics) == {"train/net_loss", "gradients/net"} for metrics in logged)
    assert {metrics["train/net_loss"].item() for metrics in logged} <= set(losses)
    assert len({metrics["train/net_loss"].item() for metrics in logged}) == len(logged)  # Not one overwritten tensor.


class GradientOverwritingModule(CountingModule):
    """A CountingModule whose action selection overwrites the gradients in place, as a CUDA-graph replay of action
    selection or of a later update overwrites the memory of the gradients an earlier graph replay produced."""

    def training_step(self, batch, visualize=False):
        outputs = super().training_step(batch, visualize)
        self.updates[-1]["grad_norm"] = torch.cat([p.grad.flatten() for p in self.net.parameters()]).norm().item()
        return outputs

    def select_action(self, obs, is_first=False, mode="train", instruction=None):
        for param in self.net.parameters():
            if param.grad is not None:
                param.grad.fill_(float("nan"))
        return super().select_action(obs, is_first, mode, instruction)


@pytest.mark.parametrize("async_updates", [False, True])
def test_rounds_log_the_gradient_norms_of_their_last_update(tmp_path, async_updates):
    """Measured when the update ran, not when the round is logged: with async_updates action selection and other
    updates replay their CUDA graphs in between."""
    module = GradientOverwritingModule(fakes.FakeBatchEnv(2, episode_lengths=[4, 7]), async_updates=async_updates)
    logger = fit_sold(module, tmp_path)
    rounds = [record for record in read_metrics(logger.log_dir) if "gradients/net" in record]
    assert len(rounds) >= 3
    for record in rounds:
        last_update = module.updates[int(record["train/updates_this_run"]) - 1]
        assert record["gradients/net"] == pytest.approx(last_update["grad_norm"])


def test_async_updates_without_profiling(tmp_path):
    module, records = _recorded_fit(tmp_path, fakes.make_fake_env(), async_updates=True, profile=False)
    assert module.updates and not any(key.startswith("timing/") for key in set().union(*records))


# --------------------------------------------------------------------------------- when nothing can be learned
@pytest.fixture
def buffer_warnings(monkeypatch):
    """The replay buffer's warnings about episodes too short to store, recorded (see tests/unit/test_training.py)."""
    from sold.data import ring_buffer

    messages = []
    monkeypatch.setattr(
        ring_buffer, "warnings", SimpleNamespace(warn=lambda message, **kwargs: messages.append(message))
    )
    return messages


@pytest.mark.parametrize("async_updates", [False, True])
def test_async_updates_learn_nothing_from_episodes_too_short_to_store(tmp_path, async_updates, buffer_warnings):
    module, records = _recorded_fit(
        tmp_path, fakes.FakeBatchEnv(2, episode_lengths=[1, 1]), async_updates=async_updates, max_steps=30
    )
    assert module.num_steps >= 30 and not module.updates and module.owed_updates == 0
    assert not any("train/net_loss" in record for record in records)


def test_async_updates_skip_the_updates_earned_before_any_sequence_is_stored(tmp_path):
    """As the synchronous rounds do: an update with nothing to sample is not made up for later."""
    settings = dict(num_seed=0, update_freq=4, num_updates=1, max_steps=40)
    synchronous, _ = _recorded_fit(tmp_path / "sync", fakes.make_fake_env(), async_updates=False, **settings)
    asynchronous, _ = _recorded_fit(tmp_path / "async", fakes.make_fake_env(), async_updates=True, **settings)
    first_episode_end = 8  # Of 8 steps: the first sequences are stored at step 8.
    assert all(update["num_steps"] >= first_episode_end for update in asynchronous.updates)
    # The rounds skip the updates of the steps before (to 8, sync) or before the step in flight (to 7, async).
    assert synchronous.num_updates_this_run - 1 <= asynchronous.num_updates_this_run <= synchronous.num_updates_this_run


# --------------------------------------------------------------------------------------- checkpoints and errors
@pytest.mark.parametrize("resume_async", [False, True])
def test_async_checkpoints_resume_in_either_mode(tmp_path, resume_async):
    first, _ = _recorded_fit(tmp_path / "first", fakes.FakeBatchEnv(2, episode_lengths=[4, 7]), async_updates=True)
    checkpoints = sorted(Path(tmp_path / "first").glob("**/checkpoints/*.ckpt"))
    checkpoint = torch.load(checkpoints[-1], weights_only=False)
    assert checkpoint["num_steps"] <= first.num_steps and checkpoint["hyper_parameters"] == {}
    resumed = CountingModule(fakes.FakeBatchEnv(2, episode_lengths=[4, 7]), async_updates=resume_async, max_steps=90)
    fit_sold(resumed, tmp_path / "resumed", checkpoint=checkpoints[-1])
    assert resumed.num_steps >= 90 and resumed.updates and resumed.owed_updates == 0
    assert resumed.replay_buffer.num_episodes > checkpoint["replay_buffer_info"].num_episodes


def test_a_failed_update_with_a_step_in_flight_leaves_the_runner_free(tmp_path):
    module = CountingModule(fakes.FakeBatchEnv(2, episode_lengths=[4, 7]), async_updates=True)
    module.fail_at_update = 3  # The step-0 update, then two before the third, which runs with a step in flight.
    with pytest.raises(RuntimeError, match="update failed"):
        fit_sold(module, tmp_path / "failed")
    assert len(module.updates) == 3 and not module.runner.in_flight and not module.env.in_flight
    module.fail_at_update = None
    fit_sold(module, tmp_path / "again")  # A new fit starts afresh.
    assert module.num_steps >= 60 and module.owed_updates == 0


def test_a_failed_update_lets_the_environment_processes_close(tmp_path):
    env = VectorEnv(functools.partial(fakes.make_seeded_fake_env, max_episode_steps=4), num_envs=2)
    module = CountingModule(env, async_updates=True, max_steps=30)
    module.fail_at_update = 3
    try:
        with pytest.raises(RuntimeError, match="update failed"):
            fit_sold(module, tmp_path)
        assert not env.in_flight  # The step in flight was gathered.
    finally:
        start = time.perf_counter()
        env.close()
    assert time.perf_counter() - start < 5 and not any(process.is_alive() for process in env.processes)


# -------------------------------------------------------------------------------------------------------- SOLD
def test_sold_trains_with_async_updates(tmp_path):
    sold = make_tiny_sold(fakes.FakeBatchEnv(2), async_updates=True, save_replay_buffer=False)
    logger = fit_sold(sold, tmp_path)
    assert sold.hparams["async_updates"] is True and sold.num_steps >= 40 and sold.owed_updates == 0
    records = read_metrics(logger.log_dir)
    losses = [record["train/actor_loss"] for record in records if "train/actor_loss" in record]
    assert losses and all(torch.isfinite(torch.tensor(losses)))
    checkpoint = sorted(Path(logger.log_dir).glob("checkpoints/*.ckpt"))[-1]
    assert torch.load(checkpoint, weights_only=False)["hyper_parameters"]["async_updates"] is True


def test_checkpoints_saved_before_async_updates_load_with_the_default(tmp_path):
    from sold.train_sold import SOLDModule

    sold = make_tiny_sold(max_steps=10)  # The seed steps only; the step-0 evaluation saves a checkpoint.
    assert sold.async_updates is True and sold.hparams["async_updates"] is True
    logger = fit_sold(sold, tmp_path)
    path = next(Path(logger.log_dir).glob("checkpoints/*.ckpt"))
    checkpoint = torch.load(path, weights_only=False)
    del checkpoint["hyper_parameters"]["async_updates"]  # As in checkpoints of earlier versions.
    torch.save(checkpoint, path)
    assert SOLDModule.load(path, env=fakes.make_fake_env()).async_updates is True


def test_async_updates_mark_cuda_graph_steps(tmp_path, monkeypatch):
    marks, selections = [], []
    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: marks.append(True))
    sold = make_tiny_sold(max_steps=20, num_updates=2, save_replay_buffer=False, async_updates=True)
    sold.cudagraphs = True  # As compile_stages sets it for CUDA-graph modes; the stages stay eager here.
    select_action = sold.select_action

    def counting_select_action(*args, **kwargs):
        selections.append(1)
        return select_action(*args, **kwargs)

    monkeypatch.setattr(sold, "select_action", counting_select_action)
    fit_sold(sold, tmp_path)
    assert len(marks) == sold.num_updates_this_run + len(selections) and selections


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "update_freq, max_steps, autocast_dtype", [(5, 30, None), (10, 60, None), (10, 60, "bfloat16")]
)
def test_async_updates_with_cuda_graphs(tmp_path, monkeypatch, update_freq, max_steps, autocast_dtype):
    """Action selection and the updates replay their CUDA graphs interleaved: each step's actions are copied out before
    the updates run, and each round logs its own losses and gradient norms. With update_freq 10 (2 environments) some
    rounds end with steps that earned no update, so action selection replays after the round's last update and
    before its log, overwriting that update's gradients (CUDA-graph memory). bfloat16: as configs/train_sold.yaml
    trains (all stages under autocast), with the figures of the visualizing update after an evaluation."""
    monkeypatch.setattr(torch._inductor.config, "fallback_random", False)
    sold = make_tiny_sold(
        fakes.FakeBatchEnv(2),
        max_steps=max_steps,
        update_freq=update_freq,
        save_replay_buffer=False,
        async_updates=True,
    )
    logger = fit_sold(sold, tmp_path, device="cuda", compile_mode="reduce-overhead", autocast_dtype=autocast_dtype)
    rounds = [record for record in read_metrics(logger.log_dir) if "train/actor_loss" in record]
    losses = [record["train/actor_loss"] for record in rounds]
    assert len(losses) >= 3 and len(set(losses)) == len(losses)
    for name in sold.GRADIENT_NORMS:
        assert all(record[f"gradients/{name}"] > 0 for record in rounds)
    assert {"timing/learn/update_metrics_ms", "timing/learn/logging_ms"} <= set().union(*rounds)
    if max_steps > 40:  # Figures of the update after the second evaluation (eval_freq 20).
        assert list(Path(logger.log_dir).glob("**/latent_imagination-step=*.png"))
    stored = sold.replay_buffer.sample(torch.Generator().manual_seed(0))["action"]
    assert torch.isfinite(stored[:, 1:]).all()  # Actions after the first step: real ones, not NaN or overwritten.
