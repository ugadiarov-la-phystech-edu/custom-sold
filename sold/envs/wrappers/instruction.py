from collections.abc import Mapping
import gym
import numpy as np
import os
from sold.utils.t5_cache import load_t5_cache
from typing import Any


def load_token_cache(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """The {sentence: T5 token ids} cache at path (multi_object_fetch's language/embeds.pkl by default; see
    sold.utils.t5_cache.load_t5_cache)."""
    return load_t5_cache(path)[0]


class StaticInstruction(gym.Wrapper):
    """Gives the episode's whole instruction (the environment's instruction, chosen at every reset) as T5 token ids.

    instruction_ids: int64 (max_length,), padded with 0 (T5's pad id); the same from a reset to the next one. The ids
    come from token_cache or, by default, from the cache at cache_path (multi_object_fetch's language/embeds.pkl by
    default, or e.g. pkg://language_table/language/block4_block2block_t5.pkl), which must be the one the model's T5
    embeddings read (model.language.cache_path).
    """

    def __init__(
        self,
        env: gym.Env,
        max_length: int,
        token_cache: Mapping[str, Any] | None = None,
        cache_path: str | os.PathLike | None = None,
    ) -> None:
        super().__init__(env)
        if max_length < 1:
            raise ValueError(f"max_length must be positive, got {max_length}.")
        self.max_length = max_length
        self.token_cache = load_token_cache(cache_path) if token_cache is None else token_cache
        self._instruction_ids: np.ndarray | None = None

    @property
    def instruction_ids(self) -> np.ndarray:
        if self._instruction_ids is None:
            raise RuntimeError("The instruction is known only after a reset.")
        return self._instruction_ids.copy()

    def reset(self, **kwargs: Any) -> Any:
        obs = self.env.reset(**kwargs)
        self._instruction_ids = self.encode(self.env.instruction)
        return obs

    def encode(self, sentence: str) -> np.ndarray:
        """The sentence's ids, padded to max_length."""
        if sentence not in self.token_cache:
            raise KeyError(f"The instruction {sentence!r} is not in the token cache.")
        ids = np.atleast_1d(np.asarray(self.token_cache[sentence], dtype=np.int64))
        if ids.size == 0 or (ids == 0).any():
            raise ValueError(f"The instruction {sentence!r} has no ids or contains the pad id 0: {ids.tolist()}.")
        if ids.size > self.max_length:
            raise ValueError(
                f"The instruction {sentence!r} has {ids.size} ids, more than max_length={self.max_length}."
            )
        return np.pad(ids, (0, self.max_length - ids.size))
