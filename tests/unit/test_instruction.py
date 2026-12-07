"""envs.wrappers.instruction: the static instruction's T5 ids and the token cache."""

import importlib.util
import numpy as np
import pickle
import pytest
from sold import envs
from sold.envs.wrappers import instruction as instruction_module
from sold.envs.wrappers.instruction import StaticInstruction, load_token_cache
from sold.envs.wrappers.to_tensor import ToTensor
from tests import fakes
import torch
import types


def _wrapped(max_length=4, token_cache=fakes.FAKE_TOKEN_CACHE, seed=None):
    env = fakes.FakeInstructionEnv()
    env.seed(seed)
    return StaticInstruction(env, max_length, token_cache)


def test_ids_are_the_padded_instruction_and_change_only_at_reset():
    env = _wrapped(max_length=6)
    env.reset()
    assert env.instruction == "go left" and env.instruction_ids.tolist() == [352, 646, 0, 0, 0, 0]
    assert env.instruction_ids.dtype == np.int64
    for _ in range(3):
        env.step(np.ones(2))
        assert env.instruction_ids.tolist() == [352, 646, 0, 0, 0, 0]
    env.reset()
    assert env.instruction_ids.tolist() == [352, 12, 8, 269, 0, 0]


def test_ids_fill_max_length_exactly():
    env = _wrapped(max_length=4, seed=1)
    env.reset()
    assert env.instruction_ids.tolist() == [352, 12, 8, 269]


def test_ids_are_unknown_before_the_first_reset():
    with pytest.raises(RuntimeError, match="after a reset"):
        assert _wrapped().instruction_ids is None


@pytest.mark.parametrize(
    "cache, message",
    [
        ({"go left": np.array([352, 646, 1, 2, 3])}, "more than max_length=4"),
        ({"go left": np.array([], dtype=np.int64)}, "no ids"),
        ({"go left": np.array([352, 0])}, "pad id 0"),
        ({}, "not in the token cache"),
    ],
)
def test_bad_instructions_raise(cache, message):
    env = _wrapped(token_cache=cache)
    with pytest.raises((KeyError, ValueError), match=message):
        env.reset()


def test_a_scalar_cache_entry_is_one_id():
    env = _wrapped(token_cache={"go left": 352})
    env.reset()
    assert env.instruction_ids.tolist() == [352, 0, 0, 0]


def test_the_wrapper_loads_the_given_cache(tmp_path):
    env = StaticInstruction(
        fakes.FakeInstructionEnv(), 4, cache_path=fakes.write_fake_t5_cache(tmp_path / "embeds.pkl")
    )
    env.reset()
    assert env.instruction_ids.tolist() == [352, 646, 0, 0]


def test_max_length_must_be_positive():
    with pytest.raises(ValueError, match="max_length must be positive"):
        _wrapped(max_length=0)


def test_the_ids_reach_through_to_tensor():
    env = ToTensor(_wrapped())
    assert isinstance(env.reset(), torch.Tensor)
    assert env.instruction_ids.tolist() == [352, 646, 0, 0]


def test_make_env_wraps_gym_environments_only_with_an_instruction():
    env = fakes.make_fake_env(instruction={"max_length": 5})
    assert isinstance(env, ToTensor) and isinstance(env.env, StaticInstruction) and env.env.max_length == 5
    env.reset()
    assert env.instruction_ids.tolist() == [352, 646, 0, 0, 0]
    assert not isinstance(fakes.make_fake_env().env, StaticInstruction)


def test_make_env_rejects_instructions_for_other_suites():
    with pytest.raises(ValueError, match="gym, mof or language_table suite"):
        envs.make_env("dmcontrol", "cheetah-run", (16, 16), 8, 1, instruction={"max_length": 4})


def test_make_env_wraps_the_mof_suite(monkeypatch):
    import sold.envs.from_mof

    monkeypatch.setattr(sold.envs.from_mof, "make_env", lambda *args: fakes.FakeInstructionEnv(), raising=True)
    env = envs.make_env("mof", "ignored", (16, 16), 8, 1, instruction={"max_length": 4, "token_cache": {"go left": 1}})
    assert isinstance(env.env, StaticInstruction)
    env.reset()
    assert env.instruction_ids.tolist() == [1, 0, 0, 0]


def test_the_wrapper_loads_the_default_cache(monkeypatch):
    monkeypatch.setattr(instruction_module, "load_token_cache", lambda path=None: {"go left": [7, 8]})
    env = StaticInstruction(fakes.FakeInstructionEnv(), 3)
    env.reset()
    assert env.instruction_ids.tolist() == [7, 8, 0]


def _numpy2_pickle(path):
    """A cache pickled as numpy 2 does: its arrays name the module numpy._core (absent from numpy 1)."""
    data = pickle.dumps(({"go left": np.array([352, 646])}, {}, {}), protocol=2)
    if np.lib.NumpyVersion(np.__version__) < "2.0.0":
        data = data.replace(b"numpy.core.multiarray", b"numpy._core.multiarray")
    path.write_bytes(data)
    return path


def test_load_token_cache_reads_numpy_2_pickles(tmp_path):
    cache = load_token_cache(_numpy2_pickle(tmp_path / "embeds.pkl"))
    assert cache["go left"].tolist() == [352, 646]


def test_load_token_cache_reraises_other_missing_modules(tmp_path):
    path = tmp_path / "embeds.pkl"
    path.write_bytes(pickle.dumps(types.SimpleNamespace(), protocol=2).replace(b"types", b"nomodule"))
    with pytest.raises(ModuleNotFoundError, match="nomodule"):
        load_token_cache(path)


def test_load_token_cache_finds_multi_object_fetch_language(monkeypatch, tmp_path):
    package = tmp_path / "language"
    package.mkdir()
    (package / "__init__.py").write_text("")
    _numpy2_pickle(package / "embeds.pkl")
    spec = importlib.util.spec_from_file_location("multi_object_fetch.language", package / "__init__.py")
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: spec if name == "multi_object_fetch.language" else None
    )
    assert load_token_cache()["go left"].tolist() == [352, 646]


def test_load_token_cache_needs_multi_object_fetch_language(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ModuleNotFoundError, match="language package"):
        load_token_cache()


def test_load_token_cache_needs_multi_object_fetch(monkeypatch):
    def find_spec(name):
        raise ModuleNotFoundError("No module named 'multi_object_fetch'")

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    with pytest.raises(ModuleNotFoundError, match="language package"):
        load_token_cache()


def test_changing_the_returned_ids_leaves_the_instruction_unchanged():
    env = _wrapped()
    env.reset()
    env.instruction_ids[:] = -1
    assert env.instruction_ids.tolist() == [352, 646, 0, 0]


def test_an_empty_instruction_mapping_means_no_instruction():
    from sold.envs import make_env

    env = make_env("gym", "FakePixel-v0", (16, 16), 8, 1, instruction={})
    assert not isinstance(env.env, StaticInstruction)
