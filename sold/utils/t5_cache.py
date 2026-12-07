"""Caches of instructions' T5 token ids and T5-small encoder outputs: multi_object_fetch's language/embeds.pkl by
default, or another file in its format, e.g. pkg://language_table/language/block4_block2block_t5.pkl."""

import importlib.util
import numpy as np
import os
from pathlib import Path
import pickle
from typing import Any


class _NumpyCompatibleUnpickler(pickle.Unpickler):
    """Loads pickles written under numpy 2 (module numpy._core) with numpy 1 (numpy.core)."""

    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except ModuleNotFoundError:
            if not module.startswith("numpy._core"):
                raise
            return super().find_class("numpy.core" + module[len("numpy._core") :], name)


PACKAGE_SCHEME = "pkg://"


def resolve_cache_path(path: str | os.PathLike) -> str:
    """path, or for pkg://<package>/<file> (e.g. pkg://language_table/language/block4_block2block_t5.pkl) the file in
    the installed package's directory, so that configurations name caches that come with a package portably."""
    path = os.fspath(path)
    if not path.startswith("pkg:/"):
        return path
    package, _, file = path[len("pkg:/") :].lstrip("/").partition("/")  # pathlib makes pkg:// pkg:/.
    if not package or not file or os.path.isabs(file) or ".." in file.split("/"):
        raise ValueError(f"Expected a cache path {PACKAGE_SCHEME}<package>/<file inside it>, got {path!r}.")
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):  # A dotted name whose parent is missing, or a relative one.
        spec = None
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError(f"The cache {path} needs the package {package!r}.")
    locations = [os.path.join(location, file) for location in spec.submodule_search_locations]
    return next((location for location in locations if os.path.exists(location)), locations[0])


def load_t5_cache(path: str | os.PathLike | None = None) -> tuple[Any, ...]:
    """The caches of instructions, from path (multi_object_fetch's language/embeds.pkl by default; pkg://<package>/<file>
    names a package's file, see resolve_cache_path): {sentence: T5 token ids}, then (if present) {sentence: T5 encoder
    outputs (num_ids, dim)}, then the token strings."""
    if path is None:
        message = "Static instructions need multi_object_fetch with its language package."
        try:
            spec = importlib.util.find_spec("multi_object_fetch.language")
        except ModuleNotFoundError as error:  # multi_object_fetch itself is missing.
            raise ModuleNotFoundError(message) from error
        if spec is None or spec.origin is None:
            raise ModuleNotFoundError(message)
        path = Path(spec.origin).parent / "embeds.pkl"
    with open(resolve_cache_path(path), "rb") as file:
        return tuple(_NumpyCompatibleUnpickler(file).load())


def t5_sentence_table(max_length: int, path: str | os.PathLike | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The cached sentences of at most max_length ids: their ids (num_sentences, max_length), int64, and T5 encoder
    outputs (num_sentences, max_length, dim), float32, both padded with 0."""
    caches = load_t5_cache(path)
    if len(caches) < 2:
        raise ValueError("The cache has token ids but no T5 encoder outputs.")
    token_cache, embed_cache = caches[:2]
    ids, vectors = [], []
    for sentence, sentence_ids in token_cache.items():
        sentence_ids = np.atleast_1d(np.asarray(sentence_ids, dtype=np.int64))
        if sentence == "<pad>" or sentence_ids.size > max_length:
            continue
        if (sentence_ids == 0).any():
            raise ValueError(f"{sentence!r} contains the pad id 0: {sentence_ids.tolist()}.")
        if sentence not in embed_cache:
            raise ValueError(f"{sentence!r} has no T5 encoder outputs in the cache.")
        sentence_vectors = np.atleast_2d(np.asarray(embed_cache[sentence], dtype=np.float32))
        if len(sentence_vectors) != sentence_ids.size:
            raise ValueError(f"{sentence!r} has {sentence_ids.size} ids but {len(sentence_vectors)} T5 vectors.")
        padding = max_length - sentence_ids.size
        ids.append(np.pad(sentence_ids, (0, padding)))
        vectors.append(np.pad(sentence_vectors, ((0, padding), (0, 0))))
    if not ids:
        raise ValueError(f"No cached instruction has at most max_length={max_length} ids.")
    return np.stack(ids), np.stack(vectors)
