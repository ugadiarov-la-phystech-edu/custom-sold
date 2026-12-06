"""SOLD with static instructions: the reward predictor, actor and critic read them in training, imagination and action
selection; the dynamics model and SAVi do not."""

from pathlib import Path
import pytest
from tests import fakes
from tests.conftest import fit_sold, make_tiny_sold, read_metrics
from tests.golden import references
from tests.unit.test_autocast import STAGES as AUTOCAST_STAGES
from tests.unit.test_compile import _assert_same_training
import torch

pytestmark = pytest.mark.usefixtures("eager_randomness")

LANGUAGE = {"max_length": 4, "embed_dim": 6, "vocab_size": 1000}
IDS = torch.tensor([[352, 646, 0, 0], [352, 12, 8, 269]])  # The fake instructions (tests.fakes.FAKE_TOKEN_CACHE).
HEADS = ("reward_predictor", "actor", "critic", "critic_target")


def _env(num_envs=1, max_length=4):
    instruction = {"max_length": max_length}
    if num_envs == 1:
        return fakes.make_fake_env(instruction=instruction)
    return fakes.FakeBatchEnv(num_envs, instruction=instruction)


def _sold(env=None, **overrides):
    return make_tiny_sold(env if env is not None else _env(), **({"language": LANGUAGE} | overrides))


def _batch(sold, device="cpu"):
    """The fixed batch of the goldens, with instruction i % 2 for sequence i at every step."""
    images, actions, rewards = references._tiny_sold_batch(sold)
    batch_size, sequence_length = images.shape[:2]
    instruction = IDS[torch.arange(batch_size) % 2].unsqueeze(1).expand(-1, sequence_length, -1).clone()
    batch = {"obs": images * 255, "action": actions, "reward": rewards, "instruction": instruction}
    return {key: value.to(device) for key, value in batch.items()}


def _steps(sold, num_steps, device="cpu"):
    """As tests/unit/test_compile.py's _steps, with instructions."""
    sold.to(device).train()
    sold.optimizers = sold.configure_optimizers()
    batch = _batch(sold, device)
    losses, gradients = [], {}
    for step in range(num_steps):
        torch.manual_seed(step)
        if sold.cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()
        outputs = sold.training_step(batch)
        losses.append({key: value.detach().clone() for key, value in outputs.items() if key.endswith("_loss")})
        if step == 0:
            gradients = {name: p.grad.clone() for name, p in sold.named_parameters() if p.grad is not None}
    return losses, gradients


def _record_instructions(sold, monkeypatch):
    """The instruction argument of every call of the heads."""
    calls = {head: [] for head in HEADS}
    for head in HEADS:
        module = getattr(sold, head)

        def forward(*args, _forward=module.forward, _calls=calls[head], **kwargs):
            _calls.append(kwargs.get("instruction"))
            return _forward(*args, **kwargs)

        monkeypatch.setattr(module, "forward", forward)
    return calls


# ---------------------------------------------------------------------------------- construction
def test_the_heads_are_built_with_language_and_the_world_model_without():
    sold = _sold()
    assert sold.language == LANGUAGE and sold.hparams["language"] == LANGUAGE
    for head in HEADS:
        assert getattr(sold, head).instruction_encoder is not None
    assert not any(
        "instruction" in name or "grounding" in name for name, _ in sold.dynamics_predictor.named_parameters()
    )
    assert not any("instruction" in name or "grounding" in name for name, _ in sold.autoencoder.named_parameters())
    assert make_tiny_sold().language is None


# ---------------------------------------------------------------------------------- training
def test_every_head_reads_the_windows_instruction(monkeypatch):
    sold = _sold()
    sold.optimizers = sold.configure_optimizers()
    calls = _record_instructions(sold, monkeypatch)
    batch = _batch(sold)
    sold.training_step(batch)
    assert all(calls[head] for head in HEADS)
    for head in HEADS:
        assert all(torch.equal(instruction, batch["instruction"][:, 0]) for instruction in calls[head]), head
    assert len(calls["actor"]) == sold.imagination_horizon  # One call per imagined step.


def test_imagination_from_every_start_repeats_the_instruction_per_start(monkeypatch):
    sold = _sold(**references.EVERY_START)
    sold.optimizers = sold.configure_optimizers()
    calls = _record_instructions(sold, monkeypatch)
    batch = _batch(sold)
    sold.training_step(batch)
    starts = sold.sequence_length - sold.max_num_context + 1
    expected = batch["instruction"][:, 0].repeat_interleave(starts, dim=0)
    assert all(torch.equal(instruction, expected) for instruction in calls["actor"])
    assert torch.equal(calls["critic_target"][0], expected)


def test_training_steps_change_the_heads_language_parameters():
    sold = _sold()
    before = {name: p.clone() for name, p in sold.named_parameters() if "instruction_encoder" in name}
    losses, gradients = _steps(sold, 2)
    assert all(torch.isfinite(value).all() for step in losses for value in step.values())
    for head in ("reward_predictor", "actor", "critic"):
        assert gradients[f"{head}.instruction_encoder.embedding.weight"].abs().sum() > 0
    after = dict(sold.named_parameters())
    assert any(not torch.equal(after[name], value) for name, value in before.items())


def test_the_reward_predictor_learns_instruction_dependent_rewards():
    torch.manual_seed(0)
    sold = _sold()
    slots = torch.randn(2, 5, sold.autoencoder.num_slots, sold.autoencoder.slot_dim)
    rewards = torch.tensor([[1.0], [-1.0]]).expand(-1, 5)  # The same scenes, rewarded by the instruction.
    optimizer = torch.optim.Adam(sold.reward_predictor.parameters(), lr=3e-3)
    for _ in range(150):
        loss = -sold.reward_predictor(slots, instruction=IDS).log_prob(rewards.unsqueeze(-1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    first = sold.reward_predictor(slots[:1], instruction=IDS[:1]).mean
    swapped = sold.reward_predictor(slots[:1], instruction=IDS[1:]).mean
    assert first.mean() > 0.5 and swapped.mean() < -0.5  # The same scene, the other instruction's reward.


# ---------------------------------------------------------------------------------- acting
def test_action_selection_reads_the_instruction_like_a_full_forward():
    torch.manual_seed(0)
    sold = _sold()
    obs = torch.randint(0, 255, (3, 1, 3, 16, 16), dtype=torch.uint8)
    for t in range(3):
        action = sold._policy(obs[t], is_first=t == 0, mode="eval", instruction=IDS[:1]).clone()
    dist = sold.actor(sold._slot_history[:, :3], instruction=IDS[:1])
    expected = torch.clamp(dist.mode[:, -1], sold.actor.lower_bound, sold.actor.upper_bound)
    assert torch.allclose(action, expected, atol=1e-5)
    other = sold._policy(obs[0], is_first=True, mode="eval", instruction=IDS[1:]).clone()
    first = sold._policy(obs[0], is_first=True, mode="eval", instruction=IDS[:1]).clone()
    assert not torch.allclose(other, first)


@pytest.mark.parametrize("num_envs", [1, 2])
def test_fit_with_static_instructions_trains_and_resumes(tmp_path, num_envs):
    sold = _sold(_env(num_envs))
    logger = fit_sold(sold, tmp_path / "first")
    records = read_metrics(logger.log_dir)
    losses = [record["train/reward_loss"] for record in records if "train/reward_loss" in record]
    assert losses and all(abs(loss) < 1e6 for loss in losses)
    assert sold.replay_buffer.ring_buffer["instruction"].shape[1:] == (4,)
    checkpoint = sorted((Path(logger.log_dir) / "checkpoints").glob("*.ckpt"))[-1]
    resumed = _sold(_env(num_envs), max_steps=60)
    fit_sold(resumed, tmp_path / "second", checkpoint=checkpoint)
    assert resumed.num_steps >= 60


def test_fit_stores_each_episodes_own_instruction_when_episodes_end_apart(tmp_path):
    """Environment 0 restarts every 4 steps while environment 1 goes on: each restart brings environment 0 its next
    instruction, stored with every step of its episode."""
    sold = _sold(fakes.FakeBatchEnv(2, episode_lengths=[4, 8], instruction={"max_length": 4}), max_steps=40)
    fit_sold(sold, tmp_path)
    buffer = sold.replay_buffer
    instructions = {0: [], 50: []}
    for start, end in buffer.episode_boundaries:
        ids = torch.from_numpy(buffer.ring_buffer["instruction"][start:end])
        assert (ids == ids[0]).all()  # One instruction per episode.
        instructions[int(buffer.ring_buffer["obs"][start, 1].max())].append(ids[0].tolist())
    assert len(instructions[0]) > len(instructions[50]) >= 2
    assert {tuple(ids) for ids in instructions[0]} == {tuple(ids) for ids in IDS.tolist()}


# ---------------------------------------------------------------------------------- mismatches
def test_a_model_with_language_needs_instructions(tmp_path):
    with pytest.raises(ValueError, match="The environment has no instructions, but the model was built with"):
        fit_sold(_sold(fakes.make_fake_env()), tmp_path)
    sold = _sold()
    sold.optimizers = sold.configure_optimizers()
    batch = _batch(sold)
    del batch["instruction"]
    with pytest.raises(ValueError, match="The replay buffer has no instructions"):
        sold.training_step(batch)


def test_instructions_must_have_the_models_length(tmp_path):
    with pytest.raises(ValueError, match="instructions of 5 ids, but the model reads max_length=4"):
        fit_sold(_sold(_env(max_length=5)), tmp_path)


def test_instructions_must_be_token_ids():
    sold = _sold()
    sold.optimizers = sold.configure_optimizers()
    batch = _batch(sold)
    batch["instruction"] = batch["instruction"].float()
    with pytest.raises(ValueError, match="instructions of dtype torch.float32, not token ids"):
        sold.training_step(batch)


def test_text_off_checkpoints_keep_their_hyperparameters():
    assert "language" not in make_tiny_sold().hparams


def test_a_model_without_language_rejects_a_buffer_with_instructions():
    sold = make_tiny_sold()
    sold.optimizers = sold.configure_optimizers()
    with pytest.raises(ValueError, match="The replay buffer has instructions, but the model was built without"):
        sold.training_step(_batch(sold))


@pytest.mark.parametrize("with_language", [True, False])
def test_resuming_with_another_runs_buffer_checks_its_instructions(tmp_path, with_language):
    """A checkpoint of one model with the replay buffer of a run with or without instructions (replay_buffer=DIR)."""
    models = {"language": _sold, "plain": make_tiny_sold}
    logs = {name: Path(fit_sold(make(), tmp_path / name).log_dir) for name, make in models.items()}
    resumed, buffer = ("language", "plain") if with_language else ("plain", "language")
    checkpoint = sorted((logs[resumed] / "checkpoints").glob("*.ckpt"))[-1]
    message = "has no instructions" if with_language else "has instructions, but the model was built without"
    with pytest.raises(ValueError, match=f"The saved replay buffer {message}"):
        fit_sold(
            models[resumed](max_steps=60),
            tmp_path / "second",
            checkpoint=checkpoint,
            replay_buffer=str(logs[buffer] / "replay_buffer"),
        )
    assert not list((tmp_path / "second").rglob("*.dat"))  # Rejected before the other buffer was copied.


# ---------------------------------------------------------------------------------- compiled and bfloat16
def test_compiled_stages_with_instructions_train_like_eager_ones(monkeypatch, aot_eager):
    torch.manual_seed(0)
    eager = _sold()
    torch.manual_seed(0)
    compiled = _sold()
    compiled.compile_stages("default")
    monkeypatch.setattr(torch._dynamo.config, "error_on_recompile", True)
    _assert_same_training(_steps(compiled, 3), _steps(eager, 3))


def _episodes_of_actions(sold, obs, mode, episodes=1):
    actions = []
    for _ in range(episodes):
        torch.manual_seed(0)
        actions += [
            sold._policy(obs[t], is_first=t == 0, mode=mode, instruction=IDS.to(obs.device)).clone()
            for t in range(obs.shape[0])
        ]
    return actions


def _two_environment_models(device="cpu"):
    torch.manual_seed(0)
    eager = _sold(_env(2)).to(device)
    torch.manual_seed(0)
    return eager, _sold(_env(2)).to(device)


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_compiled_action_selection_with_instructions_equals_eager(mode, monkeypatch, aot_eager):
    eager, compiled = _two_environment_models()
    compiled.compile_stages("default", ["encode", "act"])
    obs = torch.randint(0, 255, (8, 2, 3, 16, 16), dtype=torch.uint8)
    expected = _episodes_of_actions(eager, obs, mode)
    _episodes_of_actions(compiled, obs, mode)
    monkeypatch.setattr(torch._dynamo.config, "error_on_recompile", True)
    for actual, reference in zip(_episodes_of_actions(compiled, obs, mode), expected):
        assert torch.allclose(actual, reference, atol=1e-5)


def test_bfloat16_training_with_instructions_stays_close_to_float32():
    torch.manual_seed(0)
    float32 = _sold()
    torch.manual_seed(0)
    bfloat16 = _sold()
    bfloat16.autocast_stages("bfloat16", AUTOCAST_STAGES)
    actual = _steps(bfloat16, 3)
    assert all(value.dtype == torch.float32 for step in actual[0] for value in step.values())
    assert all(gradient.dtype == torch.float32 for gradient in actual[1].values())
    _assert_same_training(actual, _steps(float32, 3), rtol=0.1, atol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("autocast", [False, True], ids=["float32", "bfloat16"])
def test_cuda_graphs_with_instructions_train_like_eager_stages(autocast):
    from torch._dynamo.utils import counters

    torch.manual_seed(0)
    eager = _sold().to("cuda")  # On the final device before compiling and autocasting.
    torch.manual_seed(0)
    graphed = _sold().to("cuda")
    graphed.fused_optimizers = eager.fused_optimizers = True
    graphed.compile_stages("reduce-overhead")
    if autocast:
        graphed.autocast_stages("bfloat16", AUTOCAST_STAGES)
        eager.autocast_stages("bfloat16", AUTOCAST_STAGES)
    (graphed_losses, graphed_gradients), (eager_losses, eager_gradients) = (
        _steps(model, 4, device="cuda") for model in (graphed, eager)
    )
    if autocast:  # Inductor keeps fused bfloat16 intermediates in float32, eager code rounds every op
        # (test_autocast.py): the losses differ by up to about 10%, small gradients (e.g. of positions) by more.
        assert graphed_gradients.keys() == eager_gradients.keys()
        _assert_same_training((graphed_losses, {}), (eager_losses, {}), rtol=0.15, atol=1e-3)
    else:
        _assert_same_training((graphed_losses, graphed_gradients), (eager_losses, eager_gradients))
    assert counters["inductor"]["cudagraph_skips"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cuda_graph_action_selection_with_instructions_equals_eager():
    from torch._dynamo.utils import counters

    eager, graphed = _two_environment_models("cuda")
    graphed.compile_stages("reduce-overhead", ["encode", "act"])
    obs = torch.randint(0, 255, (8, 2, 3, 16, 16), dtype=torch.uint8, device="cuda")
    expected = _episodes_of_actions(eager, obs, "eval", 3)
    for actual, reference in zip(_episodes_of_actions(graphed, obs, "eval", 3), expected):
        assert torch.allclose(actual, reference, atol=1e-4)
    assert counters["inductor"]["cudagraph_skips"] == 0


# ---------------------------------------------------------------------------------- frozen T5 embeddings
@pytest.fixture
def t5_language(tmp_path):
    return LANGUAGE | {"embeddings": "t5", "cache_path": str(fakes.write_fake_t5_cache(tmp_path / "embeds.pkl"))}


def test_training_with_t5_embeddings(t5_language):
    sold = _sold(language=t5_language)
    losses, gradients = _steps(sold, 2)
    assert all(torch.isfinite(value).all() for step in losses for value in step.values())
    assert gradients["reward_predictor.instruction_encoder.projection.weight"].abs().sum() > 0


def test_compiled_stages_with_t5_embeddings_train_like_eager_ones(t5_language, monkeypatch, aot_eager):
    torch.manual_seed(0)
    eager = _sold(language=t5_language)
    torch.manual_seed(0)
    compiled = _sold(language=t5_language)
    compiled.compile_stages("default")
    monkeypatch.setattr(torch._dynamo.config, "error_on_recompile", True)
    _assert_same_training(_steps(compiled, 3), _steps(eager, 3))


def test_checkpoints_with_t5_embeddings_rebuild_them_from_the_cache(t5_language, tmp_path):
    from sold.train_sold import SOLDModule

    sold = _sold(language=t5_language)
    logger = fit_sold(sold, tmp_path / "run")
    checkpoint = sorted((Path(logger.log_dir) / "checkpoints").glob("*.ckpt"))[-1]
    state = torch.load(checkpoint, weights_only=False)["state_dict"]
    assert not any("sentence_vectors" in key or "sentence_ids" in key for key in state)
    loaded = SOLDModule.load(checkpoint, env=_env())
    assert loaded.language == t5_language
    assert torch.equal(
        loaded.critic.instruction_encoder.sentence_vectors, sold.critic.instruction_encoder.sentence_vectors
    )
    sold.load_state_dict(state)  # The checkpoint's weights, not the ones after the last update.
    slots = torch.randn(2, 3, sold.autoencoder.num_slots, sold.autoencoder.slot_dim)
    assert torch.allclose(loaded.critic(slots, instruction=IDS).mean, sold.critic(slots, instruction=IDS).mean)
