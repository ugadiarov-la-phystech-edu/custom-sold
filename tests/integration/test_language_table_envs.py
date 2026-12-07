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


def make(seed=0, image_size=(64, 64)):
    return envs.make_env("language_table", NAME, image_size, max_episode_steps=50, action_repeat=2, seed=seed)


def table_of(env):
    return env.unwrapped


def test_episodes_last_50_agent_steps_of_pixels():
    env = make()
    obs = env.reset()
    assert obs.shape == (3, 64, 64) and obs.dtype == torch.uint8 and obs.float().std() > 10
    rng = np.random.default_rng(0)
    steps, done = 0, False
    while not done:
        action = torch.from_numpy(rng.uniform(-0.1, 0.1, 2).astype(np.float32))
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
            action = np.clip((start[:2] - tip) * 2, -0.1, 0.1).astype(np.float32)
            env.step(torch.from_numpy(action))
        assert np.allclose(client.getBasePositionAndOrientation(target)[0], start, atol=1e-6)


def test_frames_are_the_whole_camera_image_resized():
    from PIL import Image

    env = make(seed=2)
    obs = env.reset()
    frame = env.env.env.env.env.render()
    assert frame.shape == (180, 320, 3)  # Language-Table's camera image, not cropped.
    expected = np.array(Image.fromarray(frame).resize((64, 64)))  # As Pixels resizes it.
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
