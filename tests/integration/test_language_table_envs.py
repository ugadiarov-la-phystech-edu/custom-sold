"""The real Language-Table environment (github.com/AntoninaKOR/language-table, branch dense-fixed-target) through
SOLD's wrapper stack (needs pybullet and language_table)."""

import functools
import numpy as np
import pytest
from sold import envs
from sold.envs.from_language_table import LanguageTableWrapper
from sold.envs.vector import VectorEnv
import torch

pytest.importorskip("language_table")
pytestmark = pytest.mark.language_table

NAME = "Block4_DenseBlockToBlock_FixedTarget"


def make(seed=0, image_size=(64, 64), name=NAME):
    return envs.make_env("language_table", name, image_size, max_episode_steps=50, action_repeat=2, seed=seed)


def table_of(env):
    return env.unwrapped


def test_episodes_last_50_agent_steps_of_pixels():
    env = make()
    obs = env.reset()
    assert obs.shape == (3, 64, 64) and obs.dtype == torch.uint8 and obs.float().std() > 10
    rng = np.random.default_rng(0)
    steps, done = 0, False
    while not done:
        action = torch.from_numpy(rng.uniform(-1.0, 1.0, 2).astype(np.float32))
        obs, reward, done, info = env.step(action)
        steps += 1
        assert obs.shape == (3, 64, 64) and 0.0 <= reward <= 2.0 and isinstance(info["success"], bool)
    assert steps == 50 and info["TimeLimit.truncated"]
    assert isinstance(env.env.env.env.env, LanguageTableWrapper)


def test_fixed_target_does_not_move_when_pushed():
    env = make(seed=1)
    for _ in range(3):
        env.reset()
        table = table_of(env)
        client, target = table.pybullet_client, table.target_block_id
        start = np.array(client.getBasePositionAndOrientation(target)[0])
        for _ in range(25):  # Drive the commanded tip at the target, then through it.
            tip = np.asarray(table._target_effector_pose.translation[:2])
            action = np.clip((start[:2] - tip) * 20, -1.0, 1.0).astype(np.float32)  # x 0.1 m: twice the gap.
            env.step(torch.from_numpy(action))
        assert np.allclose(client.getBasePositionAndOrientation(target)[0], start, atol=1e-6)


def test_frames_are_the_whole_camera_image_resized():
    from PIL import Image

    env = make(seed=2, image_size=(128, 128))  # configs/environment/language_table_block4.yaml's size.
    obs = env.reset()
    frame = env.env.env.env.env.render()
    assert frame.shape == (180, 320, 3) and obs.shape == (3, 128, 128)  # Language-Table's camera image, not cropped.
    expected = np.array(Image.fromarray(frame).resize((128, 128)))  # As Pixels resizes it.
    assert torch.equal(obs, torch.from_numpy(np.moveaxis(expected, -1, 0)))


def test_seeds_reproduce_episodes_and_instructions():
    def episode(seed):
        env = make(seed=seed, image_size=(32, 32))
        frames = [env.reset()]
        for step in range(5):
            frames.append(env.step(torch.full((2,), 0.05 * (-1) ** step))[0])
        return env.env.env.env.env.instruction, torch.stack(frames)

    instruction, frames = episode(3)
    again_instruction, again_frames = episode(3)
    assert instruction == again_instruction and torch.equal(frames, again_frames)
    other_instruction, other_frames = episode(4)
    assert other_instruction != instruction or not torch.equal(other_frames, frames)


def test_scaled_dense_reward_is_half_the_dense_one_on_the_same_episode():
    from language_table.environments.rewards import block2block_dense

    if not hasattr(block2block_dense, "ScaledDenseBlockToBlockReward"):
        pytest.skip("The installed language-table fork has no ScaledDenseBlockToBlockReward.")

    def episode(name):
        env = make(seed=9, image_size=(16, 16), name=name)
        env.reset()
        rewards, successes = [], []
        for step in range(10):  # Sweeps the arm through the blocks, so the layout and both terms change.
            _, reward, _, info = env.step(torch.tensor([0.6 * (-1) ** (step // 5), 0.3], dtype=torch.float32))
            rewards.append(reward)
            successes.append(info["success"])
        return np.array(rewards), successes

    dense, dense_success = episode(NAME)
    scaled, scaled_success = episode("Block4_ScaledDenseBlockToBlock_FixedTarget")
    assert dense_success == scaled_success and not any(dense_success)
    assert np.ptp(dense) > 0  # Rewards before success that change over the episode.
    assert np.array_equal(scaled, 0.5 * dense) and ((scaled > 0) & (scaled < 1)).all()  # Summed over 2 steps.


def test_vector_env_of_real_environments():
    factory = functools.partial(envs.make_env, "language_table", NAME, (32, 32), 50, 2)
    env = VectorEnv(factory, num_envs=2, seed=5)
    try:
        first = env.reset()
        assert first.shape == (2, 3, 32, 32) and not torch.equal(first[0], first[1])
        obs, rewards, dones, infos = env.step(torch.zeros(2, *env.action_space.shape))
        assert obs.shape == (2, 3, 32, 32) and dones == [False, False] and all("success" in i for i in infos)
    finally:
        env.close()


CACHE = "pkg://language_table/language/block4_block2block_t5.pkl"  # The fork's cache of every BLOCK_4 instruction.
MAX_LENGTH = 12  # T5 ids of its longest instruction.


def test_the_forks_t5_cache_holds_every_block4_instruction():
    pytest.importorskip("language_table.language")
    from sold.utils.t5_cache import load_t5_cache, t5_sentence_table

    ids, vectors = t5_sentence_table(MAX_LENGTH, CACHE)
    assert ids.shape == (1728, MAX_LENGTH) and vectors.shape == (1728, MAX_LENGTH, 512)
    assert (ids[:, -1] != 0).any()  # max_length is the longest instruction's: no shorter one would hold them all.
    token_cache = load_t5_cache(CACHE)[0]
    env = envs.make_env(
        "language_table", NAME, (16, 16), 50, 2, seed=6, instruction={"max_length": MAX_LENGTH, "cache_path": CACHE}
    )
    rows = {tuple(row) for row in ids.tolist()}
    try:
        for _ in range(50):
            env.reset()
            expected = np.atleast_1d(token_cache[env.instruction]).tolist()
            assert env.instruction_ids[: len(expected)].tolist() == expected
            assert tuple(env.instruction_ids.tolist()) in rows
    finally:
        env.close()


def test_t5_instruction_encoder_reads_the_forks_cache():
    pytest.importorskip("language_table.language")
    from sold.modeling.sold.language import InstructionEncoder

    env = envs.make_env(
        "language_table", NAME, (16, 16), 50, 2, seed=7, instruction={"max_length": MAX_LENGTH, "cache_path": CACHE}
    )
    try:
        env.reset()
    finally:
        env.close()
    encoder = InstructionEncoder(16, MAX_LENGTH, num_heads=2, hidden_dim=32, embeddings="t5", cache_path=CACHE)
    words, padding = encoder(torch.from_numpy(env.instruction_ids)[None])
    assert words.shape == (1, MAX_LENGTH, 16) and torch.isfinite(words).all()
    assert padding[0].tolist() == (env.instruction_ids == 0).tolist()


@pytest.mark.slow
def test_sold_trains_on_language_table_with_static_instructions(tmp_path):
    pytest.importorskip("language_table.language")
    from tests.conftest import SUCCESS_METRICS, fit_sold, make_tiny_savi, make_tiny_sold, read_metrics

    env = envs.make_env(
        "language_table", NAME, (16, 16), 8, 2, seed=8, instruction={"max_length": MAX_LENGTH, "cache_path": CACHE}
    )
    language = {"max_length": MAX_LENGTH, "embeddings": "t5", "cache_path": CACHE}
    sold = make_tiny_sold(env, autoencoder=make_tiny_savi(action_dim=2), language=language, max_steps=20)
    try:
        logger = fit_sold(sold, tmp_path)
    finally:
        env.close()
    keys = set().union(*read_metrics(logger.log_dir))  # Language-Table reports success at every step.
    assert {f"{phase}/{name}" for phase in ["train", "eval"] for name in SUCCESS_METRICS} <= keys
    stored = sold.replay_buffer.ring_buffer["instruction"][: sold.replay_buffer.num_timesteps]
    assert sold.num_steps == 20 and (stored[:, 0] > 0).all()  # Every stored step has its episode's instruction.
    assert sold.replay_buffer.info.num_skipped_episodes == 0  # Fixed-length episodes: none too short to store.


@pytest.mark.slow
def test_generate_dataset_records_language_table_episodes(monkeypatch, tmp_path):
    from sold import generate_dataset
    from tests.integration.test_entry_points import run_entry_point

    out = tmp_path / "dataset"
    overrides = [f"hydra.run.dir={out}", "save_format=npz", "num_train=2", "num_val=1", "num_test=1", "num_workers=1"]
    overrides += ["env.suite=language_table", f"env.name={NAME}", "env.image_size=[16,16]", "env.max_episode_steps=4"]
    run_entry_point(monkeypatch, generate_dataset.generate_dataset, overrides)
    episode = np.load(out / "train" / "0" / "episode.npz")
    assert episode["images"].shape == (5, 16, 16, 3) and episode["actions"].shape == (4, 2)
    assert 0.1 < np.abs(episode["actions"]).max() <= 1.0 and episode["images"].std() > 10  # The policy's range.
