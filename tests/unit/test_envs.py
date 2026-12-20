"""envs: wrappers, make_env for every suite, multi_object_fetch distractor sampling, dm_control adapters."""

import functools
import gym
import importlib
import numpy as np
import os
import pytest
from sold import envs
from sold.envs.wrappers.action_repeat import SIMULATOR_SUCCESSES, ActionRepeat
from sold.envs.wrappers.continue_after_drop import ContinueAfterDrop
from sold.envs.wrappers.pixels import Pixels
from sold.envs.wrappers.time_limit import TimeLimit
from sold.envs.wrappers.to_tensor import ToTensor
import sys
from tests import fakes
import torch


def test_make_env_selects_egl(monkeypatch):
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    fakes.make_fake_env()
    assert os.environ["MUJOCO_GL"] == "egl"


def test_make_env_keeps_a_chosen_rendering_backend(monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    fakes.make_fake_env()
    assert os.environ["MUJOCO_GL"] == "osmesa"


def test_make_env_selects_egl_for_an_empty_rendering_backend(monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "")  # MuJoCo would take an empty MUJOCO_GL for glfw, which needs a display.
    fakes.make_fake_env()
    assert os.environ["MUJOCO_GL"] == "egl"


def test_action_repeat_accumulates_reward_and_stops_on_done():
    env = ActionRepeat(fakes.FakePixelEnv(episode_length=3), action_repeat=2)
    env.reset()
    _, reward, done, _ = env.step(np.ones(2))
    assert env.unwrapped.t == 2 and not done
    assert reward == pytest.approx((1 - abs(0.1 - 0.5) * 2) + (1 - abs(0.2 - 0.5) * 2))
    _, _, done, _ = env.step(np.ones(2))
    assert env.unwrapped.t == 3 and done  # Stopped after one repeat.


def test_action_repeat_reports_the_success_of_every_simulator_step():
    env = ActionRepeat(fakes.FakePixelEnv(episode_length=3), action_repeat=2)
    env.reset()
    _, _, _, info = env.step(np.array([0.3, 0.0]))  # x: 0.03, then 0.06 (successful above 0.05).
    assert info["success"] is True and info[SIMULATOR_SUCCESSES] == [False, True]
    _, _, done, info = env.step(np.array([-1.0, 0.0]))  # x: -0.04, and the episode ends after one repeat.
    assert done and info["success"] is False and info[SIMULATOR_SUCCESSES] == [False]


def test_action_repeat_keeps_unreported_simulator_steps(monkeypatch):
    inner = fakes.FakePixelEnv()
    original_step = inner.step

    def step(action):  # Reports success at even simulator steps only.
        obs, reward, done, info = original_step(action)
        return obs, reward, done, info if inner.t % 2 == 0 else {}

    monkeypatch.setattr(inner, "step", step)
    env = ActionRepeat(inner, action_repeat=3)
    env.reset()
    assert env.step(np.ones(2))[3][SIMULATOR_SUCCESSES] == [None, True, None]


def test_action_repeat_adds_no_simulator_successes_without_success_reports(monkeypatch):
    inner = fakes.FakePixelEnv()
    original_step = inner.step
    monkeypatch.setattr(inner, "step", lambda action: original_step(action)[:3] + ({"other": 1},))
    env = ActionRepeat(inner, action_repeat=2)
    env.reset()
    assert env.step(np.ones(2))[3] == {"other": 1}


def test_time_limit_truncates_and_resets():
    env = TimeLimit(fakes.FakePixelEnv(episode_length=10), max_episode_steps=2)
    env.reset()
    assert env.step(np.zeros(2))[2] is False
    _, _, done, info = env.step(np.zeros(2))
    assert done and info["TimeLimit.truncated"] is True
    env.reset()
    assert env._elapsed_steps == 0
    finished = TimeLimit(fakes.FakePixelEnv(episode_length=1), max_episode_steps=1)
    finished.reset()
    assert finished.step(np.zeros(2))[3]["TimeLimit.truncated"] is False


def test_pixels_resizes_rendered_frames():
    env = Pixels(fakes.FakePixelEnv(), image_size=(8, 6))
    obs = env.reset()
    assert obs.shape == (3, 8, 6) and obs.dtype == np.uint8  # (3, height, width), also when not square (#24).
    obs, reward, done, info = env.step(np.ones(2))
    assert obs.shape == (3, 8, 6) and "success" in info
    assert env.observation_space.shape == (3, 8, 6)
    square = Pixels(fakes.FakePixelEnv(), image_size=(8, 8))
    assert square.reset().shape == square.observation_space.shape


def test_pixels_renders_multi_object_fetch_at_target_size():
    from multi_object_fetch.env import MultiObjectFetchEnv

    class FakeMof(fakes.FakePixelEnv):
        render_sizes = []

        @property
        def unwrapped(self):
            abstract = {name: lambda self: None for name in MultiObjectFetchEnv.__abstractmethods__}
            concrete = type("ConcreteMof", (MultiObjectFetchEnv,), abstract)
            return concrete.__new__(concrete)

        def render(self, mode="rgb_array", size=None):
            self.render_sizes.append(size)
            return np.zeros((*size, 3), np.uint8)

    env = Pixels(FakeMof(), image_size=(5, 7))
    assert env.reset().shape == (3, 5, 7)
    assert FakeMof.render_sizes == [(5, 7)]


def test_to_tensor_converts_observations_and_actions():
    env = ToTensor(Pixels(fakes.FakePixelEnv(), (4, 4)))
    obs = env.reset()
    assert isinstance(obs, torch.Tensor) and obs.shape == (3, 4, 4)
    obs, _, _, _ = env.step(torch.ones(2, requires_grad=True))
    assert isinstance(obs, torch.Tensor)
    assert isinstance(env.unwrapped.actions[-1], np.ndarray)


def test_make_env_gym_suite_builds_the_wrapper_stack():
    env = envs.make_env("gym", "FakePixel-v0", (16, 16), max_episode_steps=5, action_repeat=2)
    assert isinstance(env, ToTensor) and isinstance(env.env, Pixels)
    assert isinstance(env.env.env, TimeLimit) and isinstance(env.env.env.env, ActionRepeat)
    assert env.max_episode_steps == 5
    obs, done, steps = env.reset(), False, 0
    while not done:
        obs, _, done, _ = env.step(torch.zeros(2))
        steps += 1
    assert steps == 5 and env.unwrapped.t == 10 and obs.dtype == torch.uint8


def test_make_env_rejects_unknown_suite():
    with pytest.raises(ValueError, match="Unsupported environment suite"):
        envs.make_env("atari", "x", (8, 8), 5, 1)


def test_make_env_mof_suite(monkeypatch):
    import sold.envs.from_mof as from_mof

    created = []

    def fake_make_gym_env(name, image_size, max_episode_steps, action_repeat, seed, wrap=None):
        created.append((name, image_size, max_episode_steps, action_repeat, seed))
        return Pixels(TimeLimit(fakes.FakePixelEnv(), max_episode_steps), image_size)

    monkeypatch.setattr(from_mof, "make_gym_env", fake_make_gym_env)
    env = envs.make_env("mof", "PushRed_1to3Distractors_Dense-v1", (8, 8), 50, 2, seed=5)
    assert isinstance(env, ToTensor) and isinstance(env.env, from_mof.VariableDistractorsWrapper)
    assert created[0][1:4] == ((8, 8), 50, 2)
    for _ in range(30):
        assert env.reset().shape == (3, 8, 8)
    names = [name for name, *_ in created]
    # One environment per number of distractors, created on first use and then reused (#12).
    assert sorted(names) == [f"PushRed_{n}Distractors_Dense-v1" for n in (1, 2, 3)]
    assert sorted(seed for *_, seed in created) == [6, 7, 8]  # seed + number of distractors (#11).
    wrapper = env.env
    env.close()
    assert all(inner.unwrapped.closed for inner in wrapper.envs.values())


def _run_episode(env, max_steps: int = 100):
    """The rewards and dones of an episode stepped until done (at most max_steps)."""
    env.reset()
    rewards, dones = [], []
    while not (dones and dones[-1]) and len(dones) < max_steps:
        _, reward, done, _ = env.step(np.ones(2, np.float32))  # FakePixelEnv pays 0 at its start position.
        rewards.append(reward)
        dones.append(done)
    return rewards, dones


def test_a_drop_ends_the_episode_without_continue_after_drop():
    rewards, dones = _run_episode(gym.make("FakeDropping-v0", drop_at=3))
    assert len(rewards) == 3 and dones[-1] and rewards[-1] != 0.0


def test_continue_after_drop_runs_on_at_its_reward_until_gyms_time_limit():
    env = ContinueAfterDrop(gym.make("FakeDropping-v0", drop_at=3), reward=-0.5)
    rewards, dones = _run_episode(env)
    # From the dropping step on, until gym's time limit (FakeDropping-v0's 10 steps).
    assert len(rewards) == 10 and dones == [False] * 9 + [True]
    assert rewards[2:] == [-0.5] * 8 and all(reward > 0 for reward in rewards[:2])
    rewards, _ = _run_episode(env)  # A reset clears the drop.
    assert all(reward > 0 for reward in rewards[:2]) and rewards[2] == -0.5


def test_continue_after_drop_still_ends_unstable_episodes():
    rewards, dones = _run_episode(ContinueAfterDrop(gym.make("FakeDropping-v0", drop_at=2, unstable_at=5)))
    assert len(rewards) == 5 and dones[-1] and rewards[0] > 0 and rewards[1:] == [0.0] * 4


def test_continue_after_drop_without_a_time_limit_runs_on():
    rewards, dones = _run_episode(ContinueAfterDrop(fakes.FakeDroppingEnv(drop_at=1)), max_steps=30)
    assert len(rewards) == 30 and not any(dones) and rewards == [0.0] * 30


def test_continue_after_drop_under_action_repeat_and_our_time_limit():
    from sold.envs.from_gym import make_env

    env = make_env("FakeDropping-v0", (8, 8), 4, 2, wrap=functools.partial(ContinueAfterDrop, reward=0.0))
    rewards, dones = _run_episode(env)
    # Simulator steps 1-2 pay; the drop at step 3 zeroes steps 3-8; our TimeLimit ends the episode at agent step 4.
    assert rewards[0] > 0 and rewards[1:] == [0.0] * 3 and dones == [False] * 3 + [True]


def test_make_env_mof_suite_continues_after_drops_when_asked(monkeypatch):
    import sold.envs.from_mof as from_mof

    wraps = []

    def fake_make_gym_env(name, image_size, max_episode_steps, action_repeat, seed, wrap=None):
        wraps.append(wrap)
        return Pixels(fakes.FakePixelEnv(), image_size)

    monkeypatch.setattr(from_mof, "make_gym_env", fake_make_gym_env)
    envs.make_env("mof", "StackOnto1Fixed_0to0Distractors_Shaped-v1", (8, 8), 50, 2)
    envs.make_env(
        "mof", "StackOnto1Fixed_0to0Distractors_Shaped-v1", (8, 8), 50, 2, end_on_drop=False, dropped_reward=-0.1
    )
    assert wraps[0] is None
    wrapped = wraps[1](gym.make("FakeDropping-v0"))
    assert isinstance(wrapped, ContinueAfterDrop) and wrapped.reward == -0.1


def test_make_env_rejects_end_on_drop_outside_the_mof_suite():
    with pytest.raises(ValueError, match="end_on_drop"):
        envs.make_env("gym", "FakePixel-v0", (8, 8), 5, 1, end_on_drop=False)


def test_make_env_mof_suite_without_seed(monkeypatch):
    import sold.envs.from_mof as from_mof

    seeds = []
    monkeypatch.setattr(
        from_mof,
        "make_gym_env",
        lambda name, size, steps, repeat, seed, wrap: (seeds.append(seed), Pixels(fakes.FakePixelEnv(), size))[1],
    )
    envs.make_env("mof", "PushRed_2to2Distractors_Dense-v1", (8, 8), 50, 2)
    assert seeds == [None]


def test_make_env_gym_suite_seeds_the_environment_only_when_asked():
    assert envs.make_env("gym", "FakePixel-v0", (8, 8), 5, 1, seed=11).unwrapped.seed_value == 11
    assert envs.make_env("gym", "FakePixel-v0", (8, 8), 5, 1).unwrapped.seed_value is None


def test_make_env_survival_suite_with_fake_module(monkeypatch):
    survival = fakes.install_fake_survival_suite(monkeypatch)
    env = envs.make_env("survival", "Forage", (8, 8), 10, 1, seed=3)
    assert survival.calls == [("Forage", (8, 8), 10, 1, 3)]
    from sold.envs.wrappers.to_tensordict import ToTensorDict

    assert isinstance(env, ToTensor) and isinstance(env.env, ToTensorDict)


def test_to_tensor_dict_with_fake_modules(monkeypatch):
    fakes.install_fake_gymnasium_and_tensordict(monkeypatch)
    to_tensordict = importlib.import_module("sold.envs.wrappers.to_tensordict")
    inner = fakes.FakeGymnasiumEnv()
    env = to_tensordict.ToTensorDict(inner)
    obs, info = env.reset()
    assert info == {"reset": True}
    assert obs["image"].shape == (3, 8, 8) and obs["image"].max() == 1.0
    assert torch.equal(obs["state"], torch.tensor([0.0, 1.0, 2.0]))
    obs, reward, terminated, truncated, info = env.step(torch.ones(2, requires_grad=True))
    assert (reward, terminated, truncated, info) == (0.5, False, True, {"step": True})
    assert isinstance(obs, fakes.FakeTensorDict) and isinstance(inner.received_actions[0], np.ndarray)


# BUGS_AND_PITFALLS.md #8 (fixed).
def test_survival_suite_is_usable_or_rejected_cleanly():
    try:
        envs.make_env("survival", "Forage", (16, 16), 10, 1)
    except ValueError:
        pass  # Removing the suite is a valid fix.


# BUGS_AND_PITFALLS.md #12 (fixed).
def test_distractor_wrapper_does_not_leak_environments(monkeypatch):
    import sold.envs.from_mof as from_mof

    created = []

    def fake_make_gym_env(name, image_size, max_episode_steps, action_repeat, seed, wrap=None):
        created.append(fakes.FakePixelEnv())
        return Pixels(created[-1], image_size)

    monkeypatch.setattr(from_mof, "make_gym_env", fake_make_gym_env)
    env = from_mof.make_env("PushRed_1to3Distractors_Dense-v1", (8, 8), 50, 2)
    for _ in range(30):
        env.reset()
    alive = [inner for inner in created if not inner.closed]
    assert len(alive) <= 3, f"{len(alive)} environments are still open after 30 resets"


# BUGS_AND_PITFALLS.md #15 (fixed).
def test_pixels_wrapper_does_not_require_multi_object_fetch(monkeypatch):
    monkeypatch.setitem(sys.modules, "multi_object_fetch", None)
    monkeypatch.setitem(sys.modules, "multi_object_fetch.env", None)
    monkeypatch.delitem(sys.modules, "sold.envs.wrappers.pixels")
    pixels = importlib.import_module("sold.envs.wrappers.pixels")
    assert pixels.Pixels(fakes.FakePixelEnv(), (8, 8)).reset().shape == (3, 8, 8)


# BUGS_AND_PITFALLS.md #24 (fixed).
def test_pixels_observation_matches_observation_space_for_non_square_sizes():
    env = Pixels(fakes.FakePixelEnv(), image_size=(8, 6))
    assert env.reset().shape == env.observation_space.shape


# ------------------------------------------------------------------------------- dm_control
@pytest.fixture
def dmc(monkeypatch):
    loaded = fakes.install_fake_dm_control(monkeypatch)
    module = importlib.import_module("sold.envs.from_dmcontrol")
    return module, loaded


def test_dmcontrol_make_env_validates_task(dmc):
    module, _ = dmc
    with pytest.raises(ValueError, match="Unknown dm-control task"):
        module.make_env("cheetah-run", (8, 8), 10, 2)


def test_dmcontrol_make_env_full_episode(dmc):
    module, loaded = dmc
    env = module.make_env("cup-catch", (8, 8), max_episode_steps=10, action_repeat=2, seed=7)
    assert (loaded[0].domain, loaded[0].task, loaded[0].seed) == ("ball_in_cup", "catch", 7)
    assert isinstance(env, Pixels) and env.max_episode_steps == 10
    gym_env = env.env.env
    assert isinstance(gym_env, module.TimeStepToGymWrapper)
    assert gym_env.observation_space.shape == (3,)
    assert gym_env.action_space.low.tolist() == [-1.0, -1.0] and gym_env.action_space.dtype == np.float32
    assert gym_env.reward_range is None and gym_env.metadata is None
    assert isinstance(gym_env.unwrapped, module.ExtendedTimeStepWrapper)

    obs = env.reset()
    assert obs.shape == (3, 8, 8) and loaded[0].physics.render_calls[-1] == (384, 384, 0)
    _, reward, done, info = env.step(np.ones(2, np.float32))
    assert reward == pytest.approx(2.0) and not done and info["anything"] == 0.0
    assert loaded[0].received_actions[0].dtype == np.float64
    assert np.allclose(loaded[0].received_actions[0], [2.0, 2.0])  # Rescaled from [-1, 1] to [-2, 2].
    _, reward, done, _ = env.step(np.ones(2, np.float32))
    assert done and reward == pytest.approx(1.0)  # LAST after 3 inner steps; repeat stopped early.


def test_dmcontrol_quadruped_uses_camera_two(dmc):
    module, loaded = dmc
    env = module.make_env("quadruped-walk", (8, 8), 10, 1)
    env.reset()
    assert loaded[0].physics.render_calls[-1][2] == 2


def test_dmcontrol_gym_wrapper_episode_limit(dmc):
    module, _ = dmc
    env = module.make_env("cartpole-swingup", (8, 8), 100, 1)
    gym_env = env.env.env
    gym_env.max_episode_steps = 1
    gym_env.reset()
    assert gym_env.step(np.zeros(2, np.float32))[2] is True


def test_dmcontrol_wrappers_forward_specs_and_attributes(dmc):
    module, _ = dmc
    inner = fakes.FakeDmEnv()
    dtype_env = module.ActionDTypeWrapper(inner, np.float32)
    assert dtype_env.action_spec().dtype == np.float32 and "position" in dtype_env.observation_spec()
    assert dtype_env.reset().first() and dtype_env.physics is inner.physics
    repeat_env = module.ActionRepeatWrapper(dtype_env, 3)
    assert repeat_env.action_spec().dtype == np.float32 and "position" in repeat_env.observation_spec()
    assert repeat_env.reset().first() and repeat_env.physics is inner.physics
    step = repeat_env.step(np.zeros(2, np.float32))
    assert step.last() and step.reward == pytest.approx(3.0) and step.discount == pytest.approx(0.5)

    extended = module.ExtendedTimeStepWrapper(fakes.FakeDmEnv())
    first = extended.reset()
    assert first.first() and not first.mid() and not first.last()
    assert first.reward == 0.0 and first.discount == 1.0 and first.action.tolist() == [0.0, 0.0]
    mid = extended.step(np.ones(2))
    assert mid.mid() and mid.action.tolist() == [1.0, 1.0]
    assert "position" in extended.observation_spec() and extended.physics is not None


def test_make_env_dmcontrol_suite(dmc):
    env = envs.make_env("dmcontrol", "cartpole-swingup", (8, 8), 10, 2, seed=1)
    assert isinstance(env, ToTensor) and env.reset().shape == (3, 8, 8)


# ------------------------------------------------------------------------------ Language-Table
@pytest.fixture
def table(monkeypatch):
    return fakes.install_fake_language_table(monkeypatch)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Block4_DenseBlockToBlock_FixedTarget", ("BLOCK_4", "DenseBlockToBlock", True)),
        ("Block4_ScaledDenseBlockToBlock_FixedTarget", ("BLOCK_4", "ScaledDenseBlockToBlock", True)),
        ("Block8_BlockToBlock", ("BLOCK_8", "BlockToBlock", False)),
        ("NChooseK_DenseBlockToBlock", ("N_CHOOSE_K", "DenseBlockToBlock", False)),
    ],
)
def test_language_table_names(name, expected):
    from sold.envs import from_language_table

    assert from_language_table.parse_name(name) == expected


@pytest.mark.parametrize(
    "name",
    ["", "Block4", "Block5_BlockToBlock", "Block4_Separate", "Block4_BlockToBlock_Fixed", "Block4_X_FixedTarget"],
)
def test_language_table_rejects_unknown_names(name):
    from sold.envs import from_language_table

    with pytest.raises(ValueError, match="Language-Table environment name"):
        from_language_table.parse_name(name)


@pytest.mark.parametrize("reward", ["DenseBlockToBlock", "ScaledDenseBlockToBlock"])
def test_language_table_make_env_builds_the_environment_and_wrapper_stack(table, reward):
    from sold.envs.from_language_table import LanguageTableWrapper, make_env

    env = make_env(f"Block4_{reward}_FixedTarget", (8, 6), max_episode_steps=5, action_repeat=2, seed=3)
    assert isinstance(env, Pixels) and isinstance(env.env, TimeLimit) and env.env.max_episode_steps == 5
    assert isinstance(env.env.env, ActionRepeat) and env.env.env.action_repeat == 2
    assert isinstance(env.env.env.env, LanguageTableWrapper)
    assert env.unwrapped.kwargs == dict(
        block_mode=table.blocks.LanguageTableBlockVariants.BLOCK_4,
        reward_factory=getattr(table.block2block_dense, f"{reward}Reward"),
        control_frequency=10.0,
        seed=3,
        render_text_in_image=False,  # The instruction must not be printed into the frames.
        fixed_target=True,
    )
    # The policy acts in [-1, 1] (the actor's std bounds are for such ranges); the environment moves +-0.1 m.
    assert env.action_space == gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
    assert env.unwrapped.action_space == gym.spaces.Box(-0.1, 0.1, (2,), np.float32)
    obs = env.reset()
    assert obs.shape == (3, 8, 6) and obs.dtype == np.uint8


def test_language_table_episodes_last_max_episode_steps_and_report_success(table):
    """Success (Language-Table's done, at simulator step 3) does not end the episode; the time limit does, as in
    multi_object_fetch. ActionRepeat sums the rewards of the steps it repeats."""
    env = envs.make_env("language_table", "Block4_BlockToBlock", (8, 8), max_episode_steps=5, action_repeat=2)
    assert isinstance(env, ToTensor)
    env.reset()
    rewards, successes, done = [], [], False
    while not done:
        obs, reward, done, info = env.step(torch.zeros(2))
        rewards.append(reward)
        successes.append(info["success"])
    assert rewards == [0.5, 2.0, 2.0, 2.0, 2.0] and successes == [False, True, True, True, True]
    assert info["TimeLimit.truncated"] and len(env.unwrapped.actions) == 10
    env.step(torch.tensor([0.5, -2.0]))  # Scaled to the environment's range, and clipped to it.
    assert np.allclose(env.unwrapped.actions[-1], [0.05, -0.1])
    assert isinstance(obs, torch.Tensor) and obs.shape == (3, 8, 8)
    env.reset()  # A new episode after success starts at step 0 again.
    assert not env.step(torch.zeros(2))[3]["success"]


def test_language_table_wrapper_serves_whole_frames_the_instruction_and_seeds(table):
    from sold.envs.from_language_table import make_env

    env = make_env("Block4_BlockToBlock", (10, 8), max_episode_steps=5, action_repeat=1)
    wrapper = env.env.env.env
    with pytest.raises(RuntimeError, match="after a reset"):
        _ = wrapper.instruction
    with pytest.raises(RuntimeError, match="after a reset"):
        wrapper.render()
    env.reset()
    assert wrapper.instruction == fakes.FAKE_TABLE_INSTRUCTIONS[0]
    frame = wrapper.render(mode="rgb_array")  # The whole frame, not cropped.
    assert frame.shape == (18, 32, 3) and frame.flags["C_CONTIGUOUS"]
    assert frame[0, :, 0].tolist() == list(range(32)) and frame[:, 0, 1].tolist() == list(range(18))
    assert frame[..., 2].max() == 0
    env.step(np.zeros(2, np.float32))
    assert wrapper.render()[..., 2].min() == 1  # The step's frame, without rendering again.
    env.reset()
    assert wrapper.instruction == fakes.FAKE_TABLE_INSTRUCTIONS[1]
    assert np.array_equal(wrapper.render(mode="human"), wrapper.render())  # gym's Wrapper.render default mode.
    assert env.render(size=(20, 16)).shape == (8, 16, 3)  # Videos (evaluate_sold): the frame's 18:32, even sides.
    assert env.render(size=(3, 3)).shape == (2, 2, 3)
    with pytest.raises(ValueError, match="rgb_array"):
        wrapper.render(mode="ansi")
    env.seed(7)
    assert env.unwrapped.seeds == [None, 7]


def test_language_table_suite_takes_static_instructions(table):
    token_cache = {"push the red moon to the blue cube": np.array([4, 5, 6]), "slide the star towards the cube": 9}
    env = envs.make_env(
        "language_table",
        "Block4_BlockToBlock",
        (8, 8),
        5,
        2,
        instruction={"max_length": 4, "token_cache": token_cache},
    )
    env.reset()
    assert env.instruction_ids.tolist() == [4, 5, 6, 0]
    env.reset()
    assert env.instruction_ids.tolist() == [9, 0, 0, 0]


def test_language_table_wrapper_needs_a_symmetric_action_space(table):
    from sold.envs.from_language_table import LanguageTableWrapper

    env = fakes.FakeLanguageTable(table.blocks.LanguageTableBlockVariants.BLOCK_4)
    env.action_space = gym.spaces.Box(0.0, 0.1, (2,), np.float32)
    with pytest.raises(ValueError, match="symmetric action space"):
        LanguageTableWrapper(env)
