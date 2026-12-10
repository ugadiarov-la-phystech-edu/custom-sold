"""Run the four Hydra entry points in-process with the real configs, a fake environment and toy model sizes."""

from hydra.core.global_hydra import GlobalHydra
import json
import math
import os
import pytest
from sold import evaluate_sold, generate_dataset, train_autoencoder, train_sold
import sys
from tests import fakes
from tests.conftest import make_tiny_savi, read_metrics
import torch

pytestmark = pytest.mark.slow

# make_fake_env ignores 'suite' and 'name' (kept because print_summary reads the name).
FAKE_ENV = ["env._target_=tests.fakes.make_fake_env", "env.image_size=[16,16]", "env.action_repeat=1"]
PREDICTOR = ["token_dim=8", "num_heads=2", "num_layers=1", "hidden_dim=16"]


def run_entry_point(monkeypatch, main, overrides):
    GlobalHydra.instance().clear()
    monkeypatch.setattr(sys, "argv", [main.__module__ + ".py", *overrides])
    # Hydra resolves config_path="../configs" relative to the script file only when it runs as __main__.
    monkeypatch.setattr(main.__wrapped__, "__module__", "__main__")
    precision = torch.get_float32_matmul_precision()
    try:
        main()
        torch.get_float32_matmul_precision()  # Lightning calls it on GPUs; it raises if the TF32 APIs are mixed.
    finally:
        GlobalHydra.instance().clear()
        torch.set_float32_matmul_precision(precision)  # train_sold sets it for the whole process.


def sold_overrides(run_dir, savi_checkpoint, **values):
    overrides = [
        f"hydra.run.dir={run_dir}",
        f"logger.tensorboard.save_dir={run_dir}",
        "experiment=it",
        "device=cpu",
        "compile.mode=null",  # Compiling on a CPU takes minutes; tests/unit/test_compile.py covers it.
        f"model.autoencoder.checkpoint_path={savi_checkpoint}",
        "model.max_steps=30",
        "model.num_seed=10",
        "model.update_freq=5",
        "model.num_updates=1",
        "model.eval_freq=20",
        "model.num_eval_episodes=1",
        "model.batch_size=2",
        "model.buffer_capacity=300",
        "model.num_context=2",
        "model.imagination_horizon=3",
        "model.env.max_episode_steps=8",
        *[item.replace("env.", "model.env.", 1) for item in FAKE_ENV],
    ]
    for component in ["dynamics_predictor", "actor", "critic", "reward_predictor"]:
        overrides += [f"model.{component}.{item}" for item in PREDICTOR]
    # One environment in float32, unless a test asks otherwise.
    values = {"num_envs": 1, "autocast.dtype": "null"} | values
    overrides += [f"{key}={value}" for key, value in values.items()]
    return overrides


@pytest.fixture(scope="module")
def savi_checkpoint(tmp_path_factory):
    """A toy SAVi checkpoint for 16x16 images and 2-D actions, saved like train_autoencoder does."""
    import functools
    from lightning import Trainer

    path = tmp_path_factory.mktemp("savi") / "latest.ckpt"
    module = train_autoencoder.AutoencoderModule(make_tiny_savi(), functools.partial(torch.optim.Adam, lr=1e-3))
    trainer = Trainer(
        accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False, max_steps=0
    )
    trainer.strategy.connect(module)
    trainer.save_checkpoint(path)
    return path


# ---------------------------------------------------------------------------- generate_dataset
@pytest.mark.parametrize("save_format, num_workers", [("npz", 1), ("png", 2)])
def test_generate_dataset(monkeypatch, tmp_path, save_format, num_workers):
    out = tmp_path / "dataset"
    closed = []
    monkeypatch.setattr(fakes.FakePixelEnv, "close", lambda self: closed.append(self))
    run_entry_point(
        monkeypatch,
        generate_dataset.generate_dataset,
        [
            f"hydra.run.dir={out}",
            f"save_format={save_format}",
            "num_train=3",
            "num_val=2",
            "num_test=1",
            f"num_workers={num_workers}",
            "env.max_episode_steps=4",
            *FAKE_ENV,
        ],
    )
    for split, count in [("train", 3), ("val", 2), ("test", 1)]:
        assert sorted(os.listdir(out / split)) == [str(i) for i in range(count)]
    files = os.listdir(out / "train" / "0")
    assert "episode.npz" in files and (("0.png" in files) == (save_format == "png"))
    if num_workers == 1:  # Workers close theirs in their own processes.
        assert len(closed) == 6  # One environment per episode, closed after it.


# --------------------------------------------------------------------------- train_autoencoder
AUTOENCODER = [
    "autoencoder.corrector.num_slots=2",
    "autoencoder.corrector.slot_dim=8",
    "autoencoder.corrector.hidden_dim=8",
    "autoencoder.encoder.num_channels=[4,4]",
    "autoencoder.encoder.kernel_sizes=[3,3]",
    "autoencoder.encoder.strides=[1,1]",
    "autoencoder.encoder.feature_dim=8",
    "autoencoder.decoder.num_channels=[4,4]",
    "autoencoder.decoder.kernel_sizes=[3,3]",
    "autoencoder.decoder.strides=[1,1]",
]


@pytest.mark.parametrize("wandb", [False, True])
def test_train_autoencoder(monkeypatch, tmp_path, wandb):
    from tests.conftest import write_image_dataset

    write_image_dataset(tmp_path / "data" / "run", "npz", num_episodes=(4, 2))
    fake_wandb = fakes.install_fake_wandb(monkeypatch)
    out = tmp_path / "out"
    run_entry_point(
        monkeypatch,
        train_autoencoder.train,
        [
            f"hydra.run.dir={out}",
            f"logger.tensorboard.save_dir={out}",
            f"logger.log_to_wandb={wandb}",
            f"dataset.path={tmp_path / 'data'}",
            "dataset.data_dir=run",
            "dataset.num_workers=0",
            "dataset.batch_size=2",
            "dataset.sequence_length=3",
            "trainer.max_epochs=1",
            "trainer.check_val_every_n_epoch=1",
            "trainer.accelerator=cpu",
            "callbacks.checkpoint.every_n_epochs=1",
            "callbacks.savi_decomposition.every_n_epochs=1",
            "model.scheduler.scheduler.warmup_epochs=1",
            *AUTOENCODER,
        ],
    )
    checkpoints = list(out.glob("logs/version_0/checkpoints/train_autoencoder-epoch=00-valid_loss=*.ckpt"))
    assert len(checkpoints) == 1
    autoencoder = train_autoencoder.load_autoencoder(str(checkpoints[0]))
    assert (autoencoder.num_slots, autoencoder.slot_dim) == (2, 8)
    assert list(autoencoder.decoder.image_size) == [16, 16]
    assert any(name.startswith("reconstruction-step=") for name in os.listdir(out / "logs/version_0/images"))
    assert [call[0] for call in fake_wandb.calls] == (["init", "finish"] if wandb else [])


# ------------------------------------------------------------------------- train_sold / evaluate
@pytest.fixture(scope="module")
def sold_run(tmp_path_factory, savi_checkpoint):
    monkeypatch = pytest.MonkeyPatch()
    run_dir = tmp_path_factory.mktemp("sold")
    try:
        run_entry_point(monkeypatch, train_sold.train, sold_overrides(run_dir, savi_checkpoint))
    finally:
        monkeypatch.undo()
    return run_dir


def test_train_sold_writes_checkpoints_and_metrics(sold_run):
    checkpoints_dir = sold_run / "logs" / "version_0" / "checkpoints"
    names = sorted(p.name for p in checkpoints_dir.iterdir())
    # keep_last_checkpoint_only defaults to True: the step-0 checkpoint was deleted.
    assert [n.split("-eval")[0] for n in names if n.endswith(".ckpt")] == ["sold-steps=24-episode=3"]
    assert not any(name.startswith("replay_buffer-") for name in names)  # save_replay_buffer defaults to False.
    checkpoint = torch.load(sorted(checkpoints_dir.glob("sold-steps=24*.ckpt"))[0], weights_only=False)
    assert checkpoint["replay_buffer_path"] == (sold_run / "logs" / "version_0" / "replay_buffer").resolve()
    assert (checkpoint["replay_buffer_path"] / "bookkeeping.pt").exists()
    metrics = read_metrics(sold_run / "logs/version_0")
    assert any("eval/episode_return" in record for record in metrics)
    assert (sold_run / ".hydra" / "config.yaml").exists()


def test_train_sold_with_parallel_environments(monkeypatch, tmp_path, savi_checkpoint):
    run_entry_point(monkeypatch, train_sold.train, sold_overrides(tmp_path, savi_checkpoint, num_envs=2))
    records = [json.loads(line) for line in open(next(tmp_path.glob("logs/version_0/metrics/metrics.jsonl")))]
    assert max(record["step"] for record in records) >= 30 and any("eval/episode_return" in r for r in records)
    assert next(tmp_path.glob("logs/version_0/checkpoints/*.ckpt"))


def test_train_sold_with_async_updates(monkeypatch, tmp_path, savi_checkpoint):
    overrides = sold_overrides(tmp_path, savi_checkpoint, num_envs=2, **{"model.async_updates": True})
    run_entry_point(monkeypatch, train_sold.train, overrides)
    records = [json.loads(line) for line in open(next(tmp_path.glob("logs/version_0/metrics/metrics.jsonl")))]
    assert max(record["step"] for record in records) >= 30 and any("train/actor_loss" in r for r in records)
    assert any("timing/collect/env_wait_ms" in record for record in records)
    checkpoint = torch.load(next(tmp_path.glob("logs/version_0/checkpoints/*.ckpt")), weights_only=False)
    assert checkpoint["hyper_parameters"]["async_updates"] is True


def test_train_sold_with_bfloat16_autocast(monkeypatch, tmp_path, savi_checkpoint):
    calls = []
    autocast_stages = train_sold.SOLDModule.autocast_stages

    def recording_autocast_stages(self, dtype, stages):
        calls.append((dtype, list(stages)))
        autocast_stages(self, dtype, stages)

    monkeypatch.setattr(train_sold.SOLDModule, "autocast_stages", recording_autocast_stages)
    run_entry_point(
        monkeypatch, train_sold.train, sold_overrides(tmp_path, savi_checkpoint, **{"autocast.dtype": "bfloat16"})
    )
    assert calls == [("bfloat16", ["dynamics_loss", "reward_loss", "imagination", "actor_loss", "critic_loss", "act"])]
    records = read_metrics(tmp_path / "logs/version_0")
    losses = [record["train/actor_loss"] for record in records if "train/actor_loss" in record]
    assert losses and all(math.isfinite(loss) for loss in losses)


def test_train_and_evaluate_sold_with_static_instructions(monkeypatch, tmp_path, savi_checkpoint):
    instruction = {"+model.env.instruction": "{max_length:4}"}  # tests.fakes.make_fake_env: FakeInstructionEnv.
    language = {"model.language": "{max_length:4,embed_dim:6,vocab_size:1000}"}
    run_entry_point(monkeypatch, train_sold.train, sold_overrides(tmp_path, savi_checkpoint, **instruction, **language))
    log_dir = tmp_path / "logs" / "version_0"
    losses = [record["train/reward_loss"] for record in read_metrics(log_dir) if "train/reward_loss" in record]
    assert losses and all(math.isfinite(loss) for loss in losses)
    assert any(path.name.startswith("reward_predictor_grounding") for path in (log_dir / "images").iterdir())
    checkpoint = _checkpoint_without_replay_buffer(tmp_path, tmp_path / "eval_input")
    out = tmp_path / "eval"
    monkeypatch.chdir(tmp_path)
    run_entry_point(
        monkeypatch,
        evaluate_sold.evaluate,
        [
            f"hydra.run.dir={out}",
            f"checkpoint_path='{checkpoint}'",
            "eval_episodes=2",
            "env.max_episode_steps=8",
            "+env.instruction={max_length:4}",
            *FAKE_ENV,
        ],
    )
    assert len(json.loads(open(out / "metrics.jsonl").read())["episode_returns"]) == 2


def test_train_sold_with_wandb(monkeypatch, tmp_path, savi_checkpoint):
    fake_wandb = fakes.install_fake_wandb(monkeypatch)
    precisions = []
    monkeypatch.setattr(torch, "set_float32_matmul_precision", precisions.append)
    run_entry_point(
        monkeypatch,
        train_sold.train,
        sold_overrides(tmp_path, savi_checkpoint, **{"logger.log_to_wandb": True, "model.max_steps": 10}),
    )
    assert [call[0] for call in fake_wandb.calls] == ["init", "finish"]
    assert precisions[0] == "high"  # TF32 matmuls.


def _checkpoint_without_replay_buffer(sold_run, tmp_path):
    """Copy of the newest checkpoint whose replay buffer folder is gone (bugs #4 and #6 make the other case fail)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = sold_run / "logs" / "version_0" / "checkpoints"
    source = sorted(checkpoints_dir.glob("sold-steps=24*.ckpt"))[0]
    checkpoint = torch.load(source, weights_only=False)
    checkpoint["replay_buffer_path"] = tmp_path / "deleted_replay_buffer"
    target = tmp_path / source.name
    torch.save(checkpoint, target)
    return target


def test_train_sold_resumes_from_checkpoint(monkeypatch, tmp_path, sold_run, savi_checkpoint):
    checkpoint = _checkpoint_without_replay_buffer(sold_run, tmp_path)
    run_dir = tmp_path / "resumed"
    run_entry_point(
        monkeypatch,
        train_sold.train,
        sold_overrides(run_dir, savi_checkpoint, checkpoint=f"'{checkpoint}'", **{"model.max_steps": 45}),
    )
    names = [p.name.split("-eval")[0] for p in (run_dir / "logs/version_0/checkpoints").glob("*.ckpt")]
    # Continues counting at step 24 / episode 3 (with an empty replay buffer) and evaluates when step 40 is reached.
    assert names == ["sold-steps=40-episode=5"]


@pytest.mark.parametrize("success_last_n, checkpoint_n, expected_n", [(None, None, 5), (None, 3, 3), (2, 3, 2)])
def test_evaluate_sold(monkeypatch, tmp_path, sold_run, success_last_n, checkpoint_n, expected_n):
    """The success window: the config's success_last_n, or else the checkpoint's (5 for checkpoints without one)."""
    checkpoint = _checkpoint_without_replay_buffer(sold_run, tmp_path)
    saved = torch.load(checkpoint, weights_only=False)
    saved["hyper_parameters"].pop("success_last_n", None)
    if checkpoint_n is not None:
        saved["hyper_parameters"]["success_last_n"] = checkpoint_n
    torch.save(saved, checkpoint)
    out = tmp_path / "eval"
    monkeypatch.chdir(tmp_path)
    run_entry_point(
        monkeypatch,
        evaluate_sold.evaluate,
        [
            f"hydra.run.dir={out}",
            f"checkpoint_path='{checkpoint}'",
            "eval_episodes=2",
            "env.max_episode_steps=8",
            *([] if success_last_n is None else [f"success_last_n={success_last_n}"]),
            *FAKE_ENV,
        ],
    )
    record = json.loads(open(out / "metrics.jsonl").read())
    assert record["step"] == 24 and record["checkpoint"] == str(checkpoint)
    assert record["success_last_n"] == expected_n
    assert len(record["episode_returns"]) == 2 and 0.0 <= record["last_step_success"] <= 1.0
    for name in ["mean_success", "last_n_mean_success", "max_success"]:
        episodes = record[f"episode_{name}es"]
        assert len(episodes) == 2 and all(0.0 <= value <= 1.0 for value in episodes)
        assert record[name] == pytest.approx(sum(episodes) / 2)
    assert "success_rate" not in record  # Renamed last_step_success.
    assert {"timing/eval/action_selection_ms", "timing/eval/env_step_ms"} <= record.keys()
    videos = sorted(os.listdir(out / "videos" / checkpoint.stem))
    assert videos == ["episode_high_res_0.mp4", "episode_high_res_1.mp4", "episode_obs_0.mp4", "episode_obs_1.mp4"]


def test_evaluate_sold_checks_the_success_window_before_building_an_environment(monkeypatch, tmp_path):
    built = []
    monkeypatch.setattr(evaluate_sold.hydra.utils, "instantiate", lambda *args, **kwargs: built.append(args))
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")  # Hydra raises the error instead of exiting.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "sold-steps=0.ckpt").touch()  # A checkpoint whose environment would be built.
    with pytest.raises(ValueError, match="last_n"):
        run_entry_point(
            monkeypatch,
            evaluate_sold.evaluate,
            [
                f"hydra.run.dir={tmp_path / 'eval'}",
                f"checkpoint_path={tmp_path / 'checkpoints'}",
                "success_last_n=0",
                *FAKE_ENV,
            ],
        )
    assert not built


def test_evaluate_sold_directory_without_success_info(monkeypatch, tmp_path, sold_run):
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    latest = torch.load(_checkpoint_without_replay_buffer(sold_run, checkpoints), weights_only=False)
    # A second checkpoint of the directory (the run itself kept only its last one).
    torch.save({**latest, "num_steps": 0}, checkpoints / "sold-steps=0-episode=0-eval_episode_return=0.0.ckpt")
    original_step = fakes.FakePixelEnv.step
    monkeypatch.setattr(fakes.FakePixelEnv, "step", lambda self, action: original_step(self, action)[:3] + ({},))
    closed = []
    monkeypatch.setattr(fakes.FakePixelEnv, "close", lambda self: closed.append(self))
    out = tmp_path / "eval"
    monkeypatch.chdir(tmp_path)
    run_entry_point(
        monkeypatch,
        evaluate_sold.evaluate,
        [
            f"hydra.run.dir={out}",
            f"checkpoint_path={checkpoints}",
            "eval_episodes=1",
            "env.max_episode_steps=8",
            *FAKE_ENV,
        ],
    )
    records = [json.loads(line) for line in open(out / "metrics.jsonl")]
    assert sorted(r["step"] for r in records) == [0, 24]
    # No success metric (only the window they would have used).
    assert all(record["success_last_n"] == 5 for record in records)
    assert not any("success" in key for record in records for key in record if key != "success_last_n")
    assert len(closed) == 2  # Each checkpoint's environment, after its episodes.
