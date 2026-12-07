from collections.abc import Mapping
import gym
import os
from sold.envs.from_gym import make_env as make_gym_env
from sold.envs.wrappers.instruction import StaticInstruction
from sold.envs.wrappers.to_tensor import ToTensor
from typing import Any, Optional


def make_env(
    suite: str,
    name: str,
    image_size: tuple[int, int],
    max_episode_steps: int,
    action_repeat: int,
    seed: int | None = None,
    instruction: Mapping[str, Any] | None = None,
) -> gym.Env:
    """instruction: the StaticInstruction arguments (e.g. {max_length: 8}), for the gym, mof and language_table
    suites."""
    if instruction and suite not in ("gym", "mof", "language_table"):
        raise ValueError(f"Instructions need the gym, mof or language_table suite, got {suite!r}.")
    os.environ["MUJOCO_GL"] = "egl"  # MuJoCo rendering backend; set before importing a MuJoCo suite.
    if suite == "gym":
        env = make_gym_env(name, image_size, max_episode_steps, action_repeat, seed)
    elif suite == "mof":
        from sold.envs.from_mof import make_env as make_mof_env

        env = make_mof_env(name, image_size, max_episode_steps, action_repeat, seed)
    elif suite == "language_table":
        from sold.envs.from_language_table import make_env as make_language_table_env

        env = make_language_table_env(name, image_size, max_episode_steps, action_repeat, seed)
    elif suite == "dmcontrol":
        from sold.envs.from_dmcontrol import make_env as make_dmcontrol_env

        env = make_dmcontrol_env(name, image_size, max_episode_steps, action_repeat, seed)
    elif suite == "survival":
        try:
            from sold.envs.from_survival import make_env as make_survival_env
        except ModuleNotFoundError as error:
            raise ValueError(
                "The 'survival' suite needs envs/from_survival.py, which is not part of this repository."
            ) from error
        from sold.envs.wrappers.to_tensordict import ToTensorDict

        env = make_survival_env(name, image_size, max_episode_steps, action_repeat, seed)
        env = ToTensorDict(env)
    else:
        raise ValueError(f"Unsupported environment suite: {suite}")
    if instruction:  # None or empty: no instruction.
        env = StaticInstruction(env, **instruction)
    env = ToTensor(env)
    return env
