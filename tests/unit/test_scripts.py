"""Functions in the entry-point scripts: train_autoencoder, generate_dataset and evaluate_sold."""

import ast
import functools
from hydra import compose, initialize_config_dir
from lightning import Trainer
import numpy as np
from omegaconf import OmegaConf
import os
import pytest
import re
from sold import evaluate_sold, generate_dataset
from sold.train_autoencoder import AutoencoderModule, load_autoencoder
import subprocess
import sys
from tests.conftest import CONFIGS_DIR, REPO_DIR, SOLD_DIR, make_tiny_savi, make_tiny_sold
import torch
from torch.utils.data import DataLoader, TensorDataset


# ------------------------------------------------------------------------------ train_autoencoder
def _autoencoder_module(scheduler=None):
    return AutoencoderModule(make_tiny_savi(), functools.partial(torch.optim.Adam, lr=1e-3), scheduler)


def test_configure_optimizers_without_scheduler():
    config = _autoencoder_module().configure_optimizers()
    assert set(config) == {"optimizer"} and config["optimizer"].param_groups[0]["lr"] == 1e-3


@pytest.mark.parametrize("extras", [None, {"interval": "epoch", "frequency": 2}])
def test_configure_optimizers_with_scheduler(extras):
    # As produced by Hydra from configs/train_autoencoder.yaml: a config node holding an instantiated partial.
    scheduler = OmegaConf.create({"extras": extras}, flags={"allow_objects": True})
    scheduler.scheduler = functools.partial(torch.optim.lr_scheduler.StepLR, step_size=1)
    config = _autoencoder_module(scheduler).configure_optimizers()
    assert isinstance(config["lr_scheduler"]["scheduler"], torch.optim.lr_scheduler.StepLR)
    assert config["lr_scheduler"] == {"scheduler": config["lr_scheduler"]["scheduler"], **(extras or {})}


def test_compute_reconstruction_loss_skips_first_action():
    module = _autoencoder_module()
    images, actions = torch.rand(2, 3, 3, 16, 16), torch.rand(2, 3, 2)
    with torch.no_grad():
        outputs = module.compute_reconstruction_loss(images, actions)
    assert torch.equal(outputs["images"], images)
    assert torch.allclose(outputs["reconstruction_loss"], torch.mean((outputs["reconstructions"] - images) ** 2))
    assert {"slots", "rgbs", "masks", "reconstructions"} <= set(outputs)


def _loader():
    return DataLoader(TensorDataset(torch.rand(4, 3, 3, 16, 16), torch.rand(4, 3, 2)), batch_size=2)


def test_autoencoder_fit_and_load_checkpoint(tmp_path):
    module = _autoencoder_module()
    trainer = Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, _loader(), _loader())
    assert trainer.callback_metrics["valid_loss"] == trainer.callback_metrics["valid/reconstruction_loss"]
    assert "train/reconstruction_loss" in trainer.callback_metrics
    path = tmp_path / "savi.ckpt"
    trainer.save_checkpoint(path)
    autoencoder = load_autoencoder(str(path))
    assert type(autoencoder).__name__ == "SAVi"
    for a, b in zip(autoencoder.state_dict().values(), module.autoencoder.state_dict().values()):
        assert torch.equal(a, b)


# BUGS_AND_PITFALLS.md #2 (fixed).
def test_savi_dataset_path_is_not_hardcoded():
    dataset = OmegaConf.load(CONFIGS_DIR / "train_autoencoder.yaml").dataset
    if OmegaConf.is_missing(dataset, "path") or OmegaConf.is_missing(dataset, "data_dir"):
        return  # Mandatory command-line values: nothing machine-specific in the config.
    configured = SOLD_DIR / dataset.path / dataset.data_dir
    assert configured.exists(), f"dataset points at {configured}, which only exists on the author's machine"


# BUGS_AND_PITFALLS.md #27 (fixed).
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU to create a GPU checkpoint")
def test_savi_checkpoints_saved_on_gpu_load_on_cpu(tmp_path):
    module = AutoencoderModule(make_tiny_savi().cuda(), functools.partial(torch.optim.Adam))
    trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False, max_steps=0)
    trainer.strategy.connect(module)
    trainer.save_checkpoint(tmp_path / "savi.ckpt")
    autoencoder = load_autoencoder(str(tmp_path / "savi.ckpt"))
    assert next(autoencoder.parameters()).device.type == "cpu", "a CPU-only machine could not load this checkpoint"


# ------------------------------------------------------------------------------- generate_dataset
def _dataset_cfg(save_format):
    return OmegaConf.create(
        {
            "save_format": save_format,
            "env": {
                "_target_": "tests.fakes.make_fake_env",
                "image_size": [16, 16],
                "max_episode_steps": 5,
                "action_repeat": 1,
            },
        }
    )


def test_save_episode_png(tmp_path):
    generate_dataset.save_episode(str(tmp_path / "0"), _dataset_cfg("png"))
    files = sorted(os.listdir(tmp_path / "0"))
    assert files == ["0.png", "1.png", "2.png", "3.png", "4.png", "5.png", "episode.npz"]
    data = np.load(tmp_path / "0" / "episode.npz")
    assert set(data.files) == {"actions", "rewards"}
    assert data["actions"].shape == (5, 2) and data["rewards"].shape == (5,)


def test_save_episode_npz(tmp_path):
    generate_dataset.save_episode(str(tmp_path / "0"), _dataset_cfg("npz"))
    assert os.listdir(tmp_path / "0") == ["episode.npz"]
    data = np.load(tmp_path / "0" / "episode.npz")
    assert data["images"].shape == (6, 16, 16, 3) and data["images"].dtype == np.uint8
    assert data["actions"].dtype == np.float32 and np.abs(data["actions"]).max() <= 1


def test_save_episode_rejects_unknown_format(tmp_path):
    with pytest.raises(ValueError, match="Unsupported save format"):
        generate_dataset.save_episode(str(tmp_path / "0"), _dataset_cfg("gif"))
    with pytest.raises(FileExistsError):  # Refuses to overwrite an episode folder.
        generate_dataset.save_episode(str(tmp_path / "0"), _dataset_cfg("npz"))


# BUGS_AND_PITFALLS.md #13 (fixed).
def test_savi_pretraining_uses_the_action_that_led_to_the_next_frame(tmp_path):
    from sold.data.image import NPZDataset

    cfg = OmegaConf.create(
        {
            "save_format": "npz",
            "env": {"_target_": "tests.fakes.make_fake_env", "max_episode_steps": 6, "action_repeat": 1},
        }
    )
    (tmp_path / "run" / "val").mkdir(parents=True)
    generate_dataset.save_episode(str(tmp_path / "run" / "val" / "0"), cfg)
    taken = np.load(tmp_path / "run" / "val" / "0" / "episode.npz")["actions"]  # taken[t] moves frame t -> t+1.
    images, actions = NPZDataset(str(tmp_path), "run", "val", 4)[0]

    savi = make_tiny_savi(action_conditional=True)
    used = []
    original = savi.predictor.forward
    savi.predictor.forward = lambda slots, actions: (used.append(actions[0].clone()), original(slots, actions))[1]
    AutoencoderModule(savi, functools.partial(torch.optim.Adam)).compute_reconstruction_loss(
        images[None], actions[None]
    )
    for t in range(3):  # The predictor turns the slots of frame t into a prediction for frame t + 1.
        assert torch.allclose(used[t], torch.from_numpy(taken[t])), f"step {t} uses the action of step {t + 1}"


# --------------------------------------------------------------------------------- evaluate_sold
def test_get_checkpoint_files(tmp_path, monkeypatch):
    (tmp_path / "a.ckpt").write_text("x")
    (tmp_path / "b.ckpt").write_text("x")
    (tmp_path / "notes.txt").write_text("x")
    assert evaluate_sold.get_checkpoint_files(str(tmp_path / "a.ckpt")) == [str(tmp_path / "a.ckpt")]
    assert evaluate_sold.get_checkpoint_files(str(tmp_path / "notes.txt")) == []
    assert sorted(evaluate_sold.get_checkpoint_files(str(tmp_path))) == [
        str(tmp_path / "a.ckpt"),
        str(tmp_path / "b.ckpt"),
    ]
    with pytest.raises(ValueError, match="neither a valid file nor directory"):
        evaluate_sold.get_checkpoint_files(str(tmp_path / "missing"))
    monkeypatch.setattr(evaluate_sold.hydra.utils, "get_original_cwd", lambda: str(tmp_path))
    assert evaluate_sold.get_checkpoint_files("a.ckpt") == [str(tmp_path / "a.ckpt")]


def test_render_high_res(monkeypatch):
    env = make_tiny_sold().env
    render_sizes = []
    original_render = env.unwrapped.render
    monkeypatch.setattr(
        env.unwrapped,
        "render",
        lambda mode="rgb_array", size=None: render_sizes.append(size) or original_render(mode, (64, 48)),
    )
    frame = evaluate_sold.render_high_res(env)
    assert render_sizes == [(1024, 1024)]
    assert frame.shape == (3, 64, 48) and frame.dtype == torch.float32 and frame.max() <= 1.0


# BUGS_AND_PITFALLS.md #7 (fixed).
def test_evaluation_updates_the_last_action():
    sold = make_tiny_sold()
    seen = []
    original = sold.autoencoder.encode
    sold.autoencoder.encode = lambda images, actions, prior_slots=None: (
        seen.append(actions.clone()),
        original(images, actions, prior_slots),
    )[1]
    sold.runner.play_episode(mode="eval")  # As evaluate_sold.py plays its episodes.
    assert not torch.isnan(seen[-1]).any(), "the SAVi encoder still receives the initial NaN action"


# ------------------------------------------------------------------------------------ presets
_PRESET_COMMON = [
    "model.autoencoder.checkpoint_path=../checkpoints/autoencoder/savi/push_red/latest.ckpt",
    "model.actor.num_layers=4",
    "model.critic.num_layers=4",
    "model.reward_predictor.num_layers=4",
    "model.max_steps=20000000",
    "model.eval_freq=10000",
    "model.num_eval_episodes=30",
    "model.save_replay_buffer=False",
]


@pytest.mark.parametrize(
    "preset, name, experiment, max_length, max_episode_steps",
    [
        # ReachMulticolor: 50 simulator steps, like ReachRed (pitfall #9); the others 100.
        ("reach_multicolor_s5a", "ReachMulticolor_0to4Distractors_Dense-v1", "_4layers_savi7_s5a", 8, 25),
        ("push_multicolor_s5a", "PushMulticolor_0to4Distractors_Dense-v1", "_4layers_savi8_s5a", 8, 50),
        ("pick_multicolor_s5a", "PickMulticolor_0to4Distractors_Dense-v1", "_4layers_savi8_s5a", 8, 50),
        ("stack_onto1_fixed_s5a", "StackOnto1Fixed_0to4Distractors_Staged-v1", "_staged_4layers_savi8_s5a", 13, 50),
    ],
)
def test_static_instruction_presets(preset, name, experiment, max_length, max_episode_steps):
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose("train_sold", overrides=[f"preset={preset}"])
        baseline = compose(
            "train_sold", overrides=[f"preset={preset}", "model.env.instruction=null", "model.language=null"]
        )
    model = OmegaConf.to_container(cfg.model, resolve=True)  # Not Hydra's runtime interpolations.
    env = model["env"]
    assert env["name"] == name and env["instruction"] == {"max_length": max_length}
    assert env["max_episode_steps"] == max_episode_steps and env["action_repeat"] == 2
    # Stack episodes can end early: each of the default 8 environments restarts on its own (no preset sets fewer).
    assert cfg.num_envs == 8 and "num_envs" not in (CONFIGS_DIR / "preset" / f"{preset}.yaml").read_text()
    assert model["language"] == {
        "max_length": max_length,
        "embeddings": "t5",
        "embed_dim": 32,
        "num_layers": 1,
        "grounding_layers": 1,
    }
    assert cfg.experiment.endswith(experiment) and model["actor"]["num_layers"] == 4
    assert baseline.model.env.instruction is None and baseline.model.language is None
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        learned = compose("train_sold", overrides=[f"preset={preset}", "model.language.embeddings=learned"])
    assert learned.model.language.embeddings == "learned"


@pytest.mark.parametrize("preset", [None, "push_red", "reach_multicolor_s5a", "stack_onto1_fixed_shaped_s5a"])
def test_the_actor_squashes_its_mean_by_default(preset):
    """BUGS_AND_PITFALLS.md #28: train_sold.yaml sets squash_mean, and presets that change the actor keep it."""
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose("train_sold", overrides=[] if preset is None else [f"preset={preset}"])
    assert cfg.model.actor.squash_mean is True


@pytest.mark.parametrize(
    "preset, end_on_drop",
    [
        ("stack_onto1_fixed_s5a", False),
        ("stack_onto1_fixed_shaped_s5a", False),
        ("stack_onto1_fixed_liftramp_s5a", False),
        ("stack_onto1_liftramp_s5a", False),
        ("push_red", None),
    ],
)
def test_stack_episodes_run_on_after_a_drop(preset, end_on_drop):
    """Stack environments keep an episode going at reward 0 after a block falls off the table; others keep
    make_env's default (end_on_drop=True)."""
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose("train_sold", overrides=[f"preset={preset}"])
    assert cfg.model.env.get("end_on_drop") == end_on_drop
    if end_on_drop is not None:
        assert cfg.model.env.dropped_reward == 0.0


def test_stack_shaped_preset_is_the_staged_one_with_the_shaped_reward_and_2_grounding_layers():
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        shaped = compose("train_sold", overrides=["preset=stack_onto1_fixed_shaped_s5a"])
        staged = compose(
            "train_sold",
            overrides=[
                "preset=stack_onto1_fixed_s5a",
                "experiment=stack_onto1_fixed_shaped_4layers_savi8_s5a_ground2",
                "model.env.name=StackOnto1Fixed_0to4Distractors_Shaped-v1",
                "model.language.grounding_layers=2",
            ],
        )
    assert shaped == staged


def test_stack_liftramp_preset_is_the_shaped_one_with_the_liftramp_reward():
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        liftramp = compose("train_sold", overrides=["preset=stack_onto1_fixed_liftramp_s5a"])
        shaped = compose(
            "train_sold",
            overrides=[
                "preset=stack_onto1_fixed_shaped_s5a",
                "experiment=stack_onto1_fixed_liftramp_4layers_savi8_s5a_ground2",
                "model.env.name=StackOnto1Fixed_0to4Distractors_LiftRamp-v1",
            ],
        )
    assert liftramp == shaped


def test_stack_onto1_liftramp_preset_is_the_fixed_one_with_a_free_base():
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        free = compose("train_sold", overrides=["preset=stack_onto1_liftramp_s5a"])
        fixed = compose(
            "train_sold",
            overrides=[
                "preset=stack_onto1_fixed_liftramp_s5a",
                "experiment=stack_onto1_liftramp_4layers_savi8_s5a_ground2",
                "model.env.name=StackOnto1_0to4Distractors_LiftRamp-v1",
            ],
        )
    assert free == fixed


@pytest.mark.parametrize(
    "preset, overrides",
    [
        ("push_red", ["experiment=push_red_4layers_savi8", "environment@model.env=push_red"]),
        ("pick_red_frozen", ["experiment=pick_red_4layers_savi8_frozen", "environment@model.env=pick_red"]),
        (
            "pick_red_finetune",
            [
                "experiment=pick_red_4layers_savi8_finetune",
                "environment@model.env=pick_red",
                "model.finetune_autoencoder=True",
                "model.optimization.autoencoder.learning_rate=0.00003",
            ],
        ),
    ],
)
def test_presets_equal_the_overrides_of_the_training_scripts(preset, overrides):
    """configs/preset/ replaces the remote training scripts' command-line overrides."""
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        assert compose("train_sold", overrides=[f"preset={preset}"]) == compose(
            "train_sold", overrides=overrides + _PRESET_COMMON
        )


def test_train_sold_compiles_with_cuda_graphs_by_default():
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose("train_sold")
    assert cfg.compile.mode == "reduce-overhead" and cfg.compile.stages is None


def test_train_sold_has_savi_warmup_off_by_default():
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        autoencoder = compose("train_sold").model.optimization.autoencoder
        switched_on = compose("train_sold", overrides=["model.optimization.autoencoder.warmup=True"])
    assert not autoencoder.warmup and autoencoder.warmup_updates == 300
    assert switched_on.model.optimization.autoencoder.warmup


def test_train_sold_trains_8_environments_in_bfloat16_by_default():
    from sold.train_sold import SOLDModule

    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose("train_sold")
    assert cfg.num_envs == 8 and cfg.autocast.dtype == "bfloat16"
    # With bfloat16, SAVi's encoding stays float32: slots are the same in training and action selection.
    assert set(cfg.autocast.stages) == set(SOLDModule.STAGES) - {"autoencoder", "encode"}


# ---------------------------------------------------------------------------------- all scripts
@pytest.mark.parametrize(
    "environment",
    [
        "reach_red",
        "push_red",
        "pick_red",
        "reach_multicolor",
        "push_multicolor",
        "pick_multicolor",
        "stack_onto1_fixed",
    ],
)
def test_training_and_evaluation_share_the_environment_configs(environment):
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        train = compose("train_sold", overrides=[f"environment@model.env={environment}"]).model.env
        evaluate = compose("evaluate_sold", overrides=[f"environment@env={environment}"]).env
    assert train == evaluate
    assert train.name.lower().startswith(environment.replace("_", ""))


# BUGS_AND_PITFALLS.md #16 (fixed).
def test_all_scripts_use_the_same_hydra_version_base():
    version_bases = {}
    for script in ["generate_dataset.py", "train_autoencoder.py", "train_sold.py", "evaluate_sold.py"]:
        tree = ast.parse((SOLD_DIR / script).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "main":
                keywords = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
                version_bases[script] = keywords.get("version_base", "<not set>")
    assert len(set(version_bases.values())) == 1, version_bases


def test_importing_the_code_leaves_the_process_state_alone():
    """Importing modules must not change environment variables or warning filters; entry points do."""
    probe = """
import os, warnings
import gym, hydra, lightning, matplotlib, torch, torchvision  # Third-party imports may have their own effects.
environ, filters = dict(os.environ), list(warnings.filters)
from sold import envs, evaluate_sold, generate_dataset, train_autoencoder, train_sold  # noqa: F401
assert dict(os.environ) == environ, set(os.environ.items()) ^ set(environ.items())
assert list(warnings.filters) == filters, [f for f in warnings.filters if f not in filters]
"""
    environ = {k: v for k, v in os.environ.items() if k not in ("HYDRA_FULL_ERROR", "MUJOCO_GL")}
    result = subprocess.run([sys.executable, "-c", probe], cwd=REPO_DIR, env=environ, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]


def test_language_table_preset():
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose("train_sold", overrides=["preset=language_table_block4_s5a"])
        evaluate = compose("evaluate_sold", overrides=["environment@env=language_table_block4"]).env
    model = OmegaConf.to_container(cfg.model, resolve=True)
    cache = "pkg://language_table/language/block4_block2block_t5.pkl"
    assert model["env"] == {
        "_target_": "sold.envs.make_env",
        "suite": "language_table",
        "name": "Block4_DenseBlockToBlock_FixedTarget",
        "image_size": [128, 128],  # From the camera's 180x320 images.
        "max_episode_steps": 50,  # x action_repeat 2: 100 simulator steps.
        "action_repeat": 2,
        "seed": cfg.seed,
        "instruction": {"max_length": 12, "cache_path": cache},
    }
    assert model["language"] == {
        "max_length": 12,
        "embeddings": "t5",
        "cache_path": cache,  # The model's T5 vectors and the environment's ids come from the same cache.
        "embed_dim": 32,
        "num_layers": 1,
        "grounding_layers": 1,
    }
    assert (
        model["autoencoder"]["checkpoint_path"] == "../checkpoints/autoencoder/savi/language_table_block4/latest.ckpt"
    )
    assert cfg.experiment == "language_table_block4_fixed_dense_4layers_s5a" and cfg.num_envs == 8
    assert model["actor"]["num_layers"] == 4 and model["max_steps"] == 20_000_000
    assert cfg.model.env == evaluate  # Training and evaluation share the environment config.
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        baseline = compose(
            "train_sold",
            overrides=["preset=language_table_block4_s5a", "model.env.instruction=null", "model.language=null"],
        )
        learned = compose(
            "train_sold", overrides=["preset=language_table_block4_s5a", "model.language.embeddings=learned"]
        )
    assert baseline.model.env.instruction is None and baseline.model.language is None  # The vision-only baseline.
    assert learned.model.language.embeddings == "learned"


def test_language_table_scaled_preset_is_the_dense_one_with_the_scaled_reward():
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        scaled = compose("train_sold", overrides=["preset=language_table_block4_scaled_s5a"])
        dense = compose(
            "train_sold",
            overrides=[
                "preset=language_table_block4_s5a",
                "experiment=language_table_block4_fixed_scaleddense_4layers_s5a",
                "model.env.name=Block4_ScaledDenseBlockToBlock_FixedTarget",
            ],
        )
        evaluate = compose("evaluate_sold", overrides=["environment@env=language_table_block4_scaled"]).env
    assert scaled == dense
    assert scaled.model.env == evaluate  # Training and evaluation share the environment config.


def test_the_readme_records_language_table_datasets_at_the_environments_image_size():
    """generate_dataset.py has its own env config (64x64 by default), so the README's command for the Language-Table
    SAVi dataset must pass the size of SOLD's frames: a SAVi trained at another size cannot encode them."""
    readme = (REPO_DIR / "README.md").read_text()
    command = re.search(r"python generate_dataset\.py experiment=language_table_block4 (?:.*\\\n)*.*", readme)
    assert command is not None
    image_size = re.search(r"'env\.image_size=\[(\d+),(\d+)\]'", command.group(0))  # Quoted against globbing.
    assert image_size is not None and "env.suite=language_table" in command.group(0)
    config = OmegaConf.load(CONFIGS_DIR / "environment" / "language_table_block4.yaml")
    assert [int(side) for side in image_size.groups()] == list(config.image_size) == [128, 128]
