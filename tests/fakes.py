"""Test doubles: a tiny pixel environment and fake versions of optional third-party modules."""

from collections import namedtuple
import enum
import gym
import importlib.machinery
import numpy as np
import sys
import torch
import types


class FakePixelEnv(gym.Env):
    """Deterministic 2-D point mass rendered as a small RGB image (old gym API, like multi_object_fetch)."""

    metadata = {"render.modes": ["rgb_array"]}

    def __init__(self, episode_length: int = 12, low=(-1.0, -1.0), high=(1.0, 1.0), render_size=(32, 32)) -> None:
        self.episode_length = episode_length
        self.action_space = gym.spaces.Box(np.array(low, np.float32), np.array(high, np.float32), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)
        self.render_size = render_size
        self.position = np.zeros(2, np.float32)
        self.t = 0
        self.closed = False
        self.seed_value = None
        self.actions = []

    def seed(self, seed=None):
        self.seed_value = seed
        return [seed]

    def reset(self):
        self.position[:] = 0.0
        self.t = 0
        return self.position.copy()

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        self.actions.append(action.copy())
        self.position = np.clip(self.position + 0.1 * action, -1.0, 1.0).astype(np.float32)
        self.t += 1
        reward = float(1.0 - np.abs(self.position - 0.5).sum())
        done = self.t >= self.episode_length
        return self.position.copy(), reward, done, {"success": bool(self.position[0] > 0.05)}

    def render(self, mode="rgb_array", size=None):
        height, width = size if size is not None else self.render_size
        image = np.zeros((height, width, 3), np.uint8)
        row = int((self.position[1] + 1) / 2 * (height - 1))
        col = int((self.position[0] + 1) / 2 * (width - 1))
        image[..., 1] = getattr(self, "marker", 0)  # Tells environments of a FakeBatchEnv apart.
        image[..., 2] = (self.t * 20) % 256
        image[max(row - 1, 0) : row + 2, max(col - 1, 0) : col + 2, 0] = 255
        return image

    def close(self):
        self.closed = True


# Instructions of FakeInstructionEnv with their goal's x position, and their (made-up) T5 ids.
FAKE_INSTRUCTIONS = {"go left": -0.5, "go to the right": 0.5}
FAKE_TOKEN_CACHE = {"go left": np.array([352, 646]), "go to the right": np.array([352, 12, 8, 269]), "<pad>": 0}


def write_fake_t5_cache(path, dim: int = 6):
    """An embeds.pkl like multi_object_fetch's: FAKE_TOKEN_CACHE, a longer sentence, and per-id vectors (num_ids, dim)
    whose entries encode (sentence index, position, feature) so that every row differs."""
    import pickle

    token_cache = FAKE_TOKEN_CACHE | {
        "go to the left of the red object": np.array([352, 12, 8, 646, 13, 8, 1131, 3735])
    }
    embed_cache = {"<pad>": np.zeros(dim, np.float32)}
    for index, (sentence, ids) in enumerate(item for item in token_cache.items() if item[0] != "<pad>"):
        length = np.atleast_1d(ids).size
        embed_cache[sentence] = (100 * index + 10 * np.arange(length)[:, None] + np.arange(dim)[None, :] + 1).astype(
            np.float32
        )
    with open(path, "wb") as file:
        pickle.dump((token_cache, embed_cache, {}), file)
    return path


class FakeInstructionEnv(FakePixelEnv):
    """FakePixelEnv whose episodes alternate between FAKE_INSTRUCTIONS, rewarding closeness to the instruction's goal,
    like multi_object_fetch's Multicolor tasks (instruction set at every reset). The seed picks the first instruction;
    neighboring VectorEnv workers (seeds seed + 1000 * index) start with different ones."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.num_resets = 0
        self.instruction = "go left"

    def reset(self):
        names, seed = list(FAKE_INSTRUCTIONS), self.seed_value or 0
        self.instruction = names[(seed + seed // 1000 + self.num_resets) % len(names)]
        self.num_resets += 1
        return super().reset()

    def step(self, action):
        obs, _, done, info = super().step(action)
        reward = float(1.0 - abs(self.position[0] - FAKE_INSTRUCTIONS[self.instruction]))
        return obs, reward, done, info


class FakeDroppingEnv(FakePixelEnv):
    """FakePixelEnv ended from step drop_at by a drop (info["dropped"]) and at step unstable_at by an unstable
    simulation (info["unstable"]). FakeDropping-v0 has gym's time limit of 10 steps."""

    def __init__(self, drop_at: int = 3, unstable_at: int | None = None, **kwargs) -> None:
        super().__init__(episode_length=1000, **kwargs)
        self.drop_at, self.unstable_at = drop_at, unstable_at

    def step(self, action):
        obs, reward, _, info = super().step(action)
        dropped, unstable = self.t >= self.drop_at, self.t == self.unstable_at
        return obs, reward, dropped or unstable, {**info, "dropped": dropped, "unstable": unstable}


for env_id, entry_point, max_episode_steps in [
    ("FakePixel-v0", "FakePixelEnv", None),
    ("FakeInstruction-v0", "FakeInstructionEnv", None),
    ("FakeDropping-v0", "FakeDroppingEnv", 10),
]:
    if env_id not in gym.envs.registry.env_specs:
        gym.register(id=env_id, entry_point=f"tests.fakes:{entry_point}", max_episode_steps=max_episode_steps)


def make_fake_env(
    image_size=(16, 16),
    max_episode_steps: int = 8,
    action_repeat: int = 1,
    seed=None,
    instruction=None,
    **env_kwargs,
):
    """The real SOLD wrapper stack (suite 'gym') around FakePixelEnv, or FakeInstructionEnv with instruction (the
    StaticInstruction arguments; FAKE_TOKEN_CACHE unless given)."""
    from sold.envs import make_env

    name = "FakePixel-v0"
    if instruction is not None:
        name, instruction = "FakeInstruction-v0", {"token_cache": FAKE_TOKEN_CACHE, **instruction}
    env = make_env("gym", name, tuple(image_size), max_episode_steps, action_repeat, seed, instruction)
    for key, value in env_kwargs.items():
        setattr(env.unwrapped, key, value)
    return env


def make_seeded_fake_env(seed=None, **env_kwargs):
    """A fake environment that renders seed % 256 in the green channel, to tell VectorEnv workers apart."""
    env = make_fake_env(seed=seed, **env_kwargs)
    env.unwrapped.marker = seed % 256
    return env


def make_gated_fake_env(seed=None, gate=None, **env_kwargs):
    """A seeded fake environment whose steps wait for the multiprocessing Event gate to be set (at most 60 s): shows,
    without timing, that a VectorEnv's step_async returns before its workers have stepped."""
    env = make_seeded_fake_env(seed=seed, **env_kwargs)
    step = env.step

    def gated_step(action):
        gate.wait(timeout=60)
        return step(action)

    env.step = gated_step
    return env


def make_broken_env(seed=None):
    raise ValueError("broken environment")


def make_env_failing_from_seed_1000(seed=None, **env_kwargs):
    """A fake environment whose steps raise for seeds from 1000 on (VectorEnv's workers but the first)."""
    env = make_fake_env(seed=seed, **env_kwargs)
    if seed is not None and seed >= 1000:

        def failing_step(action):
            raise ValueError("step failed")

        env.step = failing_step
    return env


class FakeBatchEnv:
    """num_envs fake environments stepped in-process, with the interface of sold.envs.vector.VectorEnv.

    Environment i renders i * 50 in the green channel. episode_lengths sets each environment's episode length.
    """

    def __init__(self, num_envs: int = 2, episode_lengths=None, **env_kwargs):
        self.envs = [make_fake_env(seed=index, **env_kwargs) for index in range(num_envs)]
        for index, env in enumerate(self.envs):
            env.unwrapped.marker = index * 50
            if episode_lengths is not None:
                env.unwrapped.episode_length = episode_lengths[index]
        self.num_envs = num_envs
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space
        self.max_episode_steps = self.envs[0].max_episode_steps
        self.instruction_ids = None
        self.closed = False
        self.pending = None  # The actions and indices of the step in flight (stepped in step_wait).

    @property
    def in_flight(self):
        return self.pending is not None

    def reset(self, indices=None):
        from sold.envs.vector import IN_FLIGHT, check_indices, replace_instruction_ids

        if self.in_flight:
            raise RuntimeError(IN_FLIGHT)
        indices = check_indices(indices, self.num_envs)
        obs = torch.stack([self.envs[index].reset() for index in indices])
        ids = [getattr(self.envs[index], "instruction_ids", None) for index in indices]
        self.instruction_ids = replace_instruction_ids(self.instruction_ids, indices, self.num_envs, ids)
        return obs

    def step(self, actions, indices=None):
        self.step_async(actions, indices)
        return self.step_wait()

    def step_async(self, actions, indices=None):
        from sold.envs.vector import IN_FLIGHT, check_actions, check_indices

        if self.in_flight:
            raise RuntimeError(IN_FLIGHT)
        indices = check_indices(indices, self.num_envs)
        check_actions(actions, self.num_envs)
        self.pending = actions.detach().clone(), indices

    def step_wait(self):
        from sold.envs.vector import NOTHING_IN_FLIGHT

        if self.pending is None:
            raise RuntimeError(NOTHING_IN_FLIGHT)
        (actions, indices), self.pending = self.pending, None
        obs, rewards, dones, infos = zip(*[self.envs[index].step(actions[index]) for index in indices])
        return torch.stack(obs), list(rewards), list(dones), list(infos)

    def close(self):
        self.closed = True


# ------------------------------------------------------------------ fake dm_control / dm_env
class StepType(enum.IntEnum):
    FIRST = 0
    MID = 1
    LAST = 2


class _TimeStep(namedtuple("TimeStep", ["step_type", "reward", "discount", "observation"])):
    def first(self):
        return self.step_type == StepType.FIRST

    def last(self):
        return self.step_type == StepType.LAST


class BoundedArray:
    def __init__(self, shape, dtype, minimum, maximum, name=None):
        self.shape, self.dtype, self.minimum, self.maximum, self.name = (
            tuple(shape),
            np.dtype(dtype),
            minimum,
            maximum,
            name,
        )


class _ShapelessSpec:
    """Observation spec without a 'shape' attribute (exercises the fallback in TimeStepToGymWrapper)."""


class FakePhysics:
    def __init__(self):
        self.render_calls = []

    def render(self, height, width, camera_id):
        self.render_calls.append((height, width, camera_id))
        return np.full((height, width, 3), 7 * camera_id, np.uint8)


class FakeDmEnv:
    """Minimal dm_control task: observation {'position': (2,), 'flag': scalar}, LAST after `length` steps."""

    def __init__(self, length=3, seed=None):
        self.length, self.seed, self.t = length, seed, 0
        self.physics = FakePhysics()
        self.received_actions = []

    def observation_spec(self):
        return {"position": BoundedArray((2,), np.float64, -1, 1), "flag": _ShapelessSpec()}

    def action_spec(self):
        return BoundedArray((2,), np.float64, -2.0, 2.0)

    def _observation(self):
        return {"position": np.full(2, float(self.t)), "flag": np.array([1.0])}

    def reset(self):
        self.t = 0
        return _TimeStep(StepType.FIRST, None, None, self._observation())

    def step(self, action):
        self.received_actions.append(np.asarray(action).copy())
        self.t += 1
        step_type = StepType.LAST if self.t >= self.length else StepType.MID
        return _TimeStep(step_type, 1.0, 0.5 if step_type == StepType.LAST else 1.0, self._observation())


class FakeActionScaleWrapper:
    """Rescales actions from [minimum, maximum] to the wrapped action spec."""

    def __init__(self, env, minimum, maximum):
        self._env, self.minimum, self.maximum = env, minimum, maximum

    def step(self, action):
        spec = self._env.action_spec()
        scale = (spec.maximum - spec.minimum) / (self.maximum - self.minimum)
        return self._env.step(spec.minimum + (np.asarray(action) - self.minimum) * scale)

    def action_spec(self):
        spec = self._env.action_spec()
        return BoundedArray(spec.shape, spec.dtype, self.minimum, self.maximum, "action")

    def observation_spec(self):
        return self._env.observation_spec()

    def reset(self):
        return self._env.reset()

    def __getattr__(self, name):
        return getattr(self._env, name)


def install_fake_dm_control(
    monkeypatch, tasks=(("cartpole", "swingup"), ("ball_in_cup", "catch"), ("quadruped", "walk"))
):
    """Install fake dm_env and dm_control modules; returns the list of FakeDmEnv instances loaded."""
    loaded = []

    dm_env = types.ModuleType("dm_env")
    dm_env.Environment = type("Environment", (), {})
    dm_env.StepType = StepType
    dm_env.specs = types.SimpleNamespace(BoundedArray=BoundedArray)

    suite = types.ModuleType("dm_control.suite")
    suite.ALL_TASKS = tuple(tasks)

    def load(domain, task, task_kwargs=None, visualize_reward=False):
        env = FakeDmEnv(seed=(task_kwargs or {}).get("random"))
        env.domain, env.task = domain, task
        loaded.append(env)
        return env

    suite.load = load
    action_scale = types.ModuleType("dm_control.suite.wrappers.action_scale")
    action_scale.Wrapper = FakeActionScaleWrapper
    wrappers = types.ModuleType("dm_control.suite.wrappers")
    wrappers.action_scale = action_scale
    suite.wrappers = wrappers
    dm_control = types.ModuleType("dm_control")
    dm_control.suite = suite

    for name, module in {
        "dm_env": dm_env,
        "dm_control": dm_control,
        "dm_control.suite": suite,
        "dm_control.suite.wrappers": wrappers,
        "dm_control.suite.wrappers.action_scale": action_scale,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "sold.envs.from_dmcontrol", raising=False)
    return loaded


# ------------------------------------------------------------- fake gymnasium / tensordict
class FakeTensorDict(dict):
    def copy(self):
        return FakeTensorDict(self)


class FakeGymnasiumWrapper:
    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)


class FakeGymnasiumEnv:
    """New-style (gymnasium) env returning dict observations with an image and a vector."""

    metadata = {}
    reward_range = (-1.0, 1.0)

    def __init__(self):
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = gym.spaces.Box(0, 255, (3, 8, 8), np.uint8)
        self.received_actions = []

    def _obs(self):
        return {"image": np.full((8, 8, 3), 255, np.uint8), "state": np.arange(3, dtype=np.float32)}

    def reset(self):
        return self._obs(), {"reset": True}

    def step(self, action):
        self.received_actions.append(action)
        return self._obs(), 0.5, False, True, {"step": True}


def install_fake_gymnasium_and_tensordict(monkeypatch):
    gymnasium = types.ModuleType("gymnasium")
    gymnasium.Wrapper = FakeGymnasiumWrapper
    tensordict = types.ModuleType("tensordict")
    tensordict.TensorDict = FakeTensorDict
    monkeypatch.setitem(sys.modules, "gymnasium", gymnasium)
    monkeypatch.setitem(sys.modules, "tensordict", tensordict)
    monkeypatch.delitem(sys.modules, "sold.envs.wrappers.to_tensordict", raising=False)


def install_fake_survival_suite(monkeypatch):
    install_fake_gymnasium_and_tensordict(monkeypatch)
    module = types.ModuleType("sold.envs.from_survival")
    module.calls = []

    def make_env(name, image_size, max_episode_steps, action_repeat, seed=0):
        module.calls.append((name, image_size, max_episode_steps, action_repeat, seed))
        return FakeGymnasiumEnv()

    module.make_env = make_env
    monkeypatch.setitem(sys.modules, "sold.envs.from_survival", module)
    return module


# -------------------------------------------------------------------------------- fake wandb
def install_fake_wandb(monkeypatch):
    wandb = types.ModuleType("wandb")
    wandb.__spec__ = importlib.machinery.ModuleSpec("wandb", None)  # Libraries probe it with find_spec.
    wandb.calls = []
    wandb.init = lambda **kwargs: wandb.calls.append(("init", kwargs))
    wandb.finish = lambda: wandb.calls.append(("finish", {}))
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    return wandb


# ------------------------------------------------------------------------ fake language_table
FAKE_TABLE_INSTRUCTIONS = ["push the red moon to the blue cube", "slide the star towards the cube"]


class FakeLanguageTable(gym.Env):
    """Language-Table's interface (old gym API): an episode ends only on success (done), here from simulator step
    success_at on. Observations hold an 18x32 frame whose red and green channels are its column and row indices (the
    blue one the step) and the instruction's UTF-8 bytes padded with 0."""

    image_size = (18, 32)
    success_at = 3

    def __init__(
        self,
        block_mode,
        reward_factory=None,
        control_frequency=10.0,
        seed=None,
        render_text_in_image=True,
        fixed_target=False,
    ) -> None:
        self.kwargs = dict(
            block_mode=block_mode,
            reward_factory=reward_factory,
            control_frequency=control_frequency,
            seed=seed,
            render_text_in_image=render_text_in_image,
            fixed_target=fixed_target,
        )
        self.action_space = gym.spaces.Box(-0.1, 0.1, (2,), np.float32)
        self.seeds = [seed]
        self.episode, self.t = -1, 0
        self.actions = []

    def seed(self, seed=None):
        self.seeds.append(seed)
        return [seed]

    def reset(self):
        self.episode, self.t = self.episode + 1, 0
        return self._obs()

    def step(self, action):
        self.actions.append(np.asarray(action))
        self.t += 1
        done = self.t >= self.success_at
        return self._obs(), 1.0 if done else 0.25, done, {"step": self.t}

    def _obs(self):
        height, width = self.image_size
        rgb = np.zeros((height, width, 3), np.uint8)
        rgb[..., 0] = np.arange(width)[None, :]
        rgb[..., 1] = np.arange(height)[:, None]
        rgb[..., 2] = self.t
        text = list(FAKE_TABLE_INSTRUCTIONS[self.episode % len(FAKE_TABLE_INSTRUCTIONS)].encode("utf-8"))
        return {"rgb": rgb, "instruction": np.array(text + [0] * (512 - len(text)), np.int32)}

    @staticmethod
    def decode_instruction(bytes_list):
        return bytes(bytes_list[bytes_list != 0].tolist()).decode("utf-8")


def install_fake_language_table(monkeypatch):
    """language_table's modules that sold.envs.from_language_table uses, with FakeLanguageTable."""
    names = ["", ".environments", ".environments.blocks", ".environments.language_table"]
    names += [".environments.rewards", ".environments.rewards.block2block", ".environments.rewards.block2block_dense"]
    modules = {name: types.ModuleType("language_table" + name) for name in names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, module.__name__, module)
        if name:
            parent, _, child = name.rpartition(".")
            setattr(modules[parent], child, module)
    modules[".environments.blocks"].LanguageTableBlockVariants = enum.Enum(
        "LanguageTableBlockVariants", {mode: mode for mode in ["BLOCK_4", "BLOCK_8", "N_CHOOSE_K"]}
    )
    modules[".environments.language_table"].LanguageTable = FakeLanguageTable
    modules[".environments.rewards.block2block"].BlockToBlockReward = type("BlockToBlockReward", (), {})
    for reward in ["DenseBlockToBlockReward", "ScaledDenseBlockToBlockReward"]:
        setattr(modules[".environments.rewards.block2block_dense"], reward, type(reward, (), {}))
    return types.SimpleNamespace(**{name.rpartition(".")[2] or "root": module for name, module in modules.items()})
