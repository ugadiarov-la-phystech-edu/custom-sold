"""The real multi_object_fetch environments through SOLD's wrapper stack (needs fbc and MuJoCo 4.1 with rendering).

multi-object-fetch-with-text's master_mujoco4 has no Multicolor or Stack environments: their tests skip without them
(requires_env, or importorskip of its language package).
"""

import functools
import gym
from hydra import compose, initialize_config_dir
import numpy as np
import pytest
import random
from sold import envs
from sold.envs.from_mof import VariableDistractorsWrapper
from sold.envs.vector import VectorEnv
from tests.conftest import CONFIGS_DIR
import torch

pytestmark = pytest.mark.mujoco


def requires_env(env_id):
    """Skip unless multi_object_fetch registers env_id (master_mujoco4 has no Multicolor or Stack environments)."""
    import multi_object_fetch  # noqa: F401  (registers the environments)

    if env_id not in gym.envs.registry.env_specs:
        pytest.skip(f"this multi_object_fetch has no {env_id}")


@pytest.mark.parametrize(
    "name",
    ["ReachRed_0to4Distractors_Dense-v1", "PushRed_0to4Distractors_Dense-v1", "PickRed_0to4Distractors_Dense-v1"],
)
def test_mof_environment_through_sold_wrappers(name):
    env = envs.make_env("mof", name, (64, 64), max_episode_steps=50, action_repeat=2)
    assert isinstance(env.env, VariableDistractorsWrapper)
    obs = env.reset()
    assert obs.shape == (3, 64, 64) and obs.dtype == torch.uint8 and obs.float().std() > 0
    obs, reward, done, info = env.step(torch.zeros(env.action_space.shape))
    assert obs.shape == (3, 64, 64) and isinstance(reward, float) and "success" in info


def test_episode_lengths_per_task():
    """Characterizes pitfall #9 (gym's own time limit): Reach ends after 25 agent steps, Push after 50."""
    lengths = {}
    for task in ["ReachRed", "PushRed"]:
        env = envs.make_env("mof", f"{task}_0to0Distractors_Dense-v1", (32, 32), 50, 2)
        env.reset()
        done, steps = False, 0
        while not done:
            _, _, done, _ = env.step(torch.zeros(env.action_space.shape))
            steps += 1
        lengths[task] = steps
    assert lengths == {"ReachRed": 25, "PushRed": 50}


@pytest.mark.xfail(
    strict=True, reason="BUGS_AND_PITFALLS.md #9: Reach episodes end after 25 steps (gym's own time limit)"
)
def test_reach_episodes_last_max_episode_steps():
    env = envs.make_env("mof", "ReachRed_0to0Distractors_Dense-v1", (64, 64), max_episode_steps=50, action_repeat=2)
    env.reset()
    steps, done = 0, False
    while not done:
        _, _, done, _ = env.step(torch.zeros(env.action_space.shape))
        steps += 1
    assert steps == 50


def test_static_instruction_of_multicolor_episodes():
    pytest.importorskip("multi_object_fetch.language")
    from sold.envs.wrappers.instruction import load_token_cache

    cache = load_token_cache()
    random.seed(0)  # The distractor count is drawn with random, each count's environment has its own seed.
    env = envs.make_env(
        "mof", "ReachMulticolor_0to4Distractors_Dense-v1", (64, 64), 50, 2, seed=0, instruction={"max_length": 8}
    )
    sentences = set()
    for _ in range(4):
        env.reset()
        ids, expected = env.instruction_ids.copy(), np.atleast_1d(cache[env.instruction]).tolist()
        assert ids[: len(expected)].tolist() == expected and not ids[len(expected) :].any()
        for _ in range(3):
            env.step(torch.zeros(env.action_space.shape))
            assert np.array_equal(env.instruction_ids, ids)  # Constant within the episode.
        sentences.add(env.instruction)
    assert len(sentences) > 1  # The target color changes between episodes.
    env.close()


# BUGS_AND_PITFALLS.md #11 (fixed).
def test_the_seed_makes_environments_reproducible():
    first = [
        envs.make_env("mof", "PushRed_2to2Distractors_Dense-v1", (64, 64), 50, 2, seed=3).reset() for _ in range(2)
    ]
    assert torch.equal(first[0], first[1])


# BUGS_AND_PITFALLS.md #40 (fixed in multi_object_fetch).
def test_reset_frames_show_the_new_scene_when_environments_alternate():
    """With one cached environment per number of distractors, each reset's frame must show that reset's scene."""
    random.seed(0)  # Picks the number of distractors at each reset.
    env = envs.make_env("mof", "PushRed_0to4Distractors_Dense-v1", (64, 64), 50, 2, seed=42)
    for _ in range(10):
        frame = env.reset()
        rerendered = env.env.env.unwrapped.render(mode="rgb_array", size=(64, 64))
        assert torch.equal(frame, torch.from_numpy(np.ascontiguousarray(np.moveaxis(rerendered, -1, 0))))
    assert len(env.env.envs) > 1  # The resets alternated between environments.


def test_vector_env_of_real_environments():
    factory = functools.partial(envs.make_env, "mof", "PushRed_0to4Distractors_Dense-v1", (64, 64), 50, 2)
    env = VectorEnv(factory, num_envs=2, seed=5)
    try:
        first = env.reset()
        assert first.shape == (2, 3, 64, 64) and not torch.equal(first[0], first[1])  # Each worker its own scenes.
        obs, rewards, dones, infos = env.step(torch.zeros(2, *env.action_space.shape))
        assert obs.shape == (2, 3, 64, 64) and dones == [False, False] and all("success" in info for info in infos)
    finally:
        env.close()
    again = VectorEnv(factory, num_envs=2, seed=5)
    try:
        assert torch.equal(again.reset(), first)  # The seed makes the workers' scenes reproducible.
    finally:
        again.close()


def test_sold_trains_on_multicolor_with_static_instructions(tmp_path):
    pytest.importorskip("multi_object_fetch.language")
    from tests.conftest import fit_sold, make_tiny_savi, make_tiny_sold

    env = envs.make_env(
        "mof", "ReachMulticolor_0to4Distractors_Dense-v1", (16, 16), 8, 2, instruction={"max_length": 8}
    )
    sold = make_tiny_sold(
        env, autoencoder=make_tiny_savi(action_dim=env.action_space.shape[0]), language={"max_length": 8}, max_steps=20
    )
    try:
        fit_sold(sold, tmp_path)
    finally:
        env.close()
    stored = sold.replay_buffer.ring_buffer["instruction"][: sold.replay_buffer.num_timesteps]
    assert sold.num_steps == 20 and (stored[:, 0] > 0).all()  # Every stored step has its episode's instruction.


@pytest.mark.parametrize(
    "environment, agent_steps", [("reach_multicolor", 25), ("push_multicolor", 50), ("pick_multicolor", 50)]
)
def test_multicolor_episodes_last_their_configs_agent_steps(environment, agent_steps):
    """ReachMulticolor's config cuts its own limit of 100 simulator steps to ReachRed's 50 (pitfall #9); Push/Pick's
    200 are cut to 100."""
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose("evaluate_sold", overrides=[f"environment@env={environment}"]).env
    name = cfg.name.replace("0to4", "0to0")
    requires_env(name.replace("0to0", "0"))
    env = envs.make_env("mof", name, (16, 16), cfg.max_episode_steps, cfg.action_repeat)
    try:
        env.reset()
        steps, done = 0, False
        while not done:
            _, _, done, _ = env.step(torch.zeros(env.action_space.shape))
            steps += 1
    finally:
        env.close()
    assert steps == agent_steps


def test_t5_embeddings_of_the_real_instructions():
    pytest.importorskip("multi_object_fetch.language")
    from sold.modeling.sold.language import InstructionEncoder
    from sold.utils.t5_cache import load_t5_cache

    token_cache, embed_cache = load_t5_cache()[:2]
    encoder = InstructionEncoder(16, max_length=8, num_heads=2, hidden_dim=32, embeddings="t5")
    sentence = np.atleast_1d(token_cache["reach the red object"])
    assert len(sentence) <= 8
    vectors = encoder.embed(torch.tensor(np.pad(sentence, (0, 8 - len(sentence))))[None])[0]
    expected = torch.from_numpy(np.asarray(embed_cache["reach the red object"], np.float32))
    assert torch.equal(vectors[: len(sentence)], expected) and not vectors[len(sentence) :].any()


def test_every_stack_instruction_fits_the_presets_max_length():
    pytest.importorskip("multi_object_fetch.language")
    from sold.utils.t5_cache import load_t5_cache

    lengths = [
        len(np.atleast_1d(ids)) for sentence, ids in load_t5_cache()[0].items() if sentence.startswith("put the")
    ]
    assert len(lengths) > 100 and max(lengths) == 13  # configs/environment/stack_onto1_fixed.yaml's max_length.


def test_static_instruction_of_stack_episodes():
    pytest.importorskip("multi_object_fetch.language")
    from sold.utils.t5_cache import load_t5_cache, t5_sentence_table

    token_cache = load_t5_cache()[0]
    sentences = {tuple(ids) for ids in t5_sentence_table(13)[0].tolist()}
    random.seed(0)
    env = envs.make_env(
        "mof", "StackOnto1Fixed_0to4Distractors_Staged-v1", (16, 16), 50, 2, instruction={"max_length": 13}
    )
    try:
        for _ in range(3):
            env.reset()
            ids, expected = env.instruction_ids, np.atleast_1d(token_cache[env.instruction]).tolist()
            assert env.instruction.startswith("put the ") and ids[: len(expected)].tolist() == expected
            assert tuple(ids.tolist()) in sentences  # The T5 table of max_length 13 holds every Stack instruction.
            _, reward, _, info = env.step(torch.zeros(env.action_space.shape))
            assert 0.0 <= reward <= 2.0 and "dropped" in info  # The Staged reward, of 2 simulator steps.
    finally:
        env.close()


def test_stack_liftramp_environment_through_sold_wrappers():
    """configs/environment/stack_onto1_fixed_liftramp.yaml's env (needs multi-object-fetch-with-text with LiftRamp)."""
    requires_env("StackOnto1Fixed_0Distractors_LiftRamp-v1")
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        name = compose("train_sold", overrides=["preset=stack_onto1_fixed_liftramp_s5a"]).model.env.name
    env = envs.make_env("mof", name, (16, 16), 50, 2)
    try:
        env.reset()
        for _ in range(3):
            _, reward, _, info = env.step(torch.zeros(env.action_space.shape))
            assert 0.0 <= reward <= 2.0 and "dropped" in info  # The LiftRamp reward, of 2 simulator steps.
        assert env.unwrapped.reward_type == "LiftRamp"
    finally:
        env.close()


def _stack_episode_with_object0_off_the_table(**kwargs):
    """The rewards of a StackOnto1Fixed Shaped episode whose block is moved off the table at the start."""
    requires_env("StackOnto1Fixed_0Distractors_Shaped-v1")
    env = envs.make_env("mof", "StackOnto1Fixed_0to0Distractors_Shaped-v1", (16, 16), 50, 2, **kwargs)
    try:
        env.reset()
        stack = env.unwrapped
        qpos = stack.sim.data.get_joint_qpos("object0:joint").copy()
        qpos[:3] = [1.9, 0.75, stack.height_offset - 0.2]  # Beyond the table's edge, below its top.
        stack.sim.data.set_joint_qpos("object0:joint", qpos)
        stack.sim.forward()
        rewards, done = [], False
        while not done:
            _, reward, done, info = env.step(torch.zeros(env.action_space.shape))
            assert info["dropped"] and not info["unstable"]
            rewards.append(reward)
        return rewards
    finally:
        env.close()


def test_stack_episodes_end_when_a_block_falls_off_the_table():
    assert len(_stack_episode_with_object0_off_the_table()) == 1


def test_stack_episodes_run_on_at_the_dropped_reward():
    rewards = _stack_episode_with_object0_off_the_table(end_on_drop=False, dropped_reward=-0.25)
    assert rewards == [-0.5] * 50  # 2 simulator steps per agent step, until the time limit.
