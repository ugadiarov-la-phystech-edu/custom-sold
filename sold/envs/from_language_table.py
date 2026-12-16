"""Language-Table (github.com/google-research/language-table; the fork github.com/AntoninaKOR/language-table, branch
dense-fixed-target, adds the dense and scaled dense block2block rewards and fixed targets) as a SOLD environment.

Episodes have a fixed length, as multi_object_fetch's: Language-Table ends an episode only on success, which here is
info["success"] instead, and the time limit ends it. Names are
{Block4|Block8|NChooseK}_{BlockToBlock|DenseBlockToBlock|ScaledDenseBlockToBlock} with an optional _FixedTarget (the
block to push the other one to cannot move), e.g. Block4_DenseBlockToBlock_FixedTarget.

Actions are in [-1, 1], as multi_object_fetch's (SOLD's actor has std bounds for such ranges), scaled to
Language-Table's (+-0.1 m moves of the arm's target). As in multi_object_fetch, info["success"] is the success of the
step's state, so an episode's (the last step's) is whether the task is solved when it ends. The frames are the camera's
whole 180x320 images resized to image_size by Pixels, which squashes them anisotropically for square sizes (about
1.8:1 horizontally, 320 / 180: e.g. for 128x128, 2.5 columns and 1.4 rows per pixel).
"""

import gym
import importlib
import numpy as np
from PIL import Image
from sold.envs.wrappers.action_repeat import ActionRepeat
from sold.envs.wrappers.pixels import Pixels
from sold.envs.wrappers.time_limit import TimeLimit
from typing import Any

BLOCK_MODES = {"Block4": "BLOCK_4", "Block8": "BLOCK_8", "NChooseK": "N_CHOOSE_K"}
# Reward name: (module in language_table.environments.rewards, class).
REWARDS = {
    "BlockToBlock": ("block2block", "BlockToBlockReward"),
    "DenseBlockToBlock": ("block2block_dense", "DenseBlockToBlockReward"),
    "ScaledDenseBlockToBlock": ("block2block_dense", "ScaledDenseBlockToBlockReward"),
}
CONTROL_FREQUENCY = 10.0  # Language-Table's default: an environment step advances the simulation by 0.1 s.


def parse_name(name: str) -> tuple[str, str, bool]:
    """The block mode (a LanguageTableBlockVariants name), the reward (a REWARDS key) and whether the target is
    fixed."""
    parts = name.split("_")
    fixed_target = parts[-1] == "FixedTarget"
    if fixed_target:
        parts = parts[:-1]
    if len(parts) != 2 or parts[0] not in BLOCK_MODES or parts[1] not in REWARDS:
        raise ValueError(
            f"Expected a Language-Table environment name {{{'|'.join(BLOCK_MODES)}}}_{{{'|'.join(REWARDS)}}}"
            f"[_FixedTarget], got {name!r}."
        )
    return BLOCK_MODES[parts[0]], parts[1], fixed_target


class LanguageTableWrapper(gym.Wrapper):
    """Language-Table with episodes that do not end by themselves (a time limit ends them): its done, the success of
    the instruction, is info["success"]. Actions in [-1, 1] are scaled to the environment's symmetric range.
    render() gives the last observation's frame without rendering again (if size (height, width) is given, e.g. for
    videos, resized to fit it with the frame's aspect ratio and even sides); instruction is the episode's sentence (for
    StaticInstruction)."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        low, high = env.action_space.low, env.action_space.high
        if not np.allclose(low, -high):
            raise ValueError(f"Expected a symmetric action space, got [{low}, {high}].")
        self.action_scale = high.astype(np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, env.action_space.shape, np.float32)
        self._frame: np.ndarray | None = None
        self._instruction: str | None = None

    @property
    def instruction(self) -> str:
        if self._instruction is None:
            raise RuntimeError("The instruction is known only after a reset.")
        return self._instruction

    def reset(self, **kwargs: Any) -> dict[str, np.ndarray]:
        obs = self.env.reset(**kwargs)
        self._observe(obs)
        self._instruction = self.env.decode_instruction(obs["instruction"])
        return obs

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, dict]:
        obs, reward, done, info = self.env.step(np.clip(action, -1.0, 1.0) * self.action_scale)
        self._observe(obs)
        return obs, float(reward), False, {**info, "success": bool(done)}

    def render(self, mode: str = "rgb_array", size: tuple[int, int] | None = None) -> np.ndarray:
        if mode not in ("rgb_array", "human"):  # gym's Wrapper.render forwards "human" by default; both give frames.
            raise ValueError(f"Only rgb_array rendering is supported, got {mode!r}.")
        if self._frame is None:
            raise RuntimeError("Frames are known only after a reset.")
        if size is None:
            return self._frame
        scale = min(size[0] / self._frame.shape[0], size[1] / self._frame.shape[1])
        height, width = (max(2, int(side * scale) // 2 * 2) for side in self._frame.shape[:2])
        return np.array(Image.fromarray(self._frame).resize((width, height), Image.BILINEAR))

    def _observe(self, obs: dict[str, np.ndarray]) -> None:
        self._frame = np.array(obs["rgb"], order="C")  # A copy: changes to the observation do not reach it.


def make_env(
    name: str, image_size: tuple[int, int], max_episode_steps: int, action_repeat: int, seed: int | None = None
) -> gym.Env:
    from language_table.environments import blocks, language_table

    block_mode, reward, fixed_target = parse_name(name)
    module, reward_class = REWARDS[reward]
    reward_factory = getattr(importlib.import_module(f"language_table.environments.rewards.{module}"), reward_class)
    env = language_table.LanguageTable(
        block_mode=blocks.LanguageTableBlockVariants[block_mode],
        reward_factory=reward_factory,
        control_frequency=CONTROL_FREQUENCY,
        seed=seed,
        render_text_in_image=False,  # Otherwise the instruction is printed into the frames.
        fixed_target=fixed_target,
    )
    env = LanguageTableWrapper(env)
    env = ActionRepeat(env, action_repeat)
    env = TimeLimit(env, max_episode_steps)
    return Pixels(env, image_size)
