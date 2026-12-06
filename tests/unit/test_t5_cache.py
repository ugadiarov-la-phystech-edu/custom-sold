"""utils/t5_cache.py: multi_object_fetch's cache of its instructions' T5 ids and T5 encoder outputs."""

import importlib.util
import numpy as np
import pickle
import pytest
from sold.utils.t5_cache import load_t5_cache, t5_sentence_table
from tests import fakes


def test_load_t5_cache_gives_the_ids_and_the_encoder_outputs(tmp_path):
    token_cache, embed_cache, _ = load_t5_cache(fakes.write_fake_t5_cache(tmp_path / "embeds.pkl"))
    assert token_cache["go left"].tolist() == [352, 646] and embed_cache["go left"].shape == (2, 6)


def test_load_t5_cache_reads_two_part_caches(tmp_path):
    """Older caches have no per-token strings."""
    path = tmp_path / "embeds.pkl"
    path.write_bytes(pickle.dumps(({"go left": np.array([1, 2])}, {"go left": np.zeros((2, 3))})))
    assert t5_sentence_table(2, path)[0].tolist() == [[1, 2]]


def test_a_cache_of_token_ids_only_has_no_t5_table(tmp_path):
    from sold.envs.wrappers.instruction import load_token_cache

    path = tmp_path / "embeds.pkl"
    path.write_bytes(pickle.dumps(({"go left": np.array([1, 2])},)))
    assert load_token_cache(path)["go left"].tolist() == [1, 2]  # Enough for the environment.
    with pytest.raises(ValueError, match="token ids but no T5 encoder outputs"):
        t5_sentence_table(2, path)


@pytest.mark.parametrize(
    "token_cache, embed_cache, message",
    [
        ({"go left": np.array([1, 0])}, {"go left": np.zeros((2, 3))}, "contains the pad id 0"),
        ({"go left": np.array([1, 2])}, {}, "has no T5 encoder outputs"),
    ],
)
def test_the_table_rejects_bad_sentences(tmp_path, token_cache, embed_cache, message):
    path = tmp_path / "embeds.pkl"
    path.write_bytes(pickle.dumps((token_cache, embed_cache, {})))
    with pytest.raises(ValueError, match=message):
        t5_sentence_table(4, path)


def test_the_table_keeps_the_sentences_that_fit_padded(tmp_path):
    ids, vectors = t5_sentence_table(4, fakes.write_fake_t5_cache(tmp_path / "embeds.pkl"))
    assert ids.dtype == np.int64 and vectors.dtype == np.float32
    assert ids.tolist() == [[352, 646, 0, 0], [352, 12, 8, 269]]  # Not <pad>, not the sentence of 8 ids.
    assert vectors.shape == (2, 4, 6)
    assert vectors[0, :2, 0].tolist() == [1, 11] and not vectors[0, 2:].any()  # Rows per id, then zeros.
    assert vectors[1, 3, 5] == 100 + 30 + 5 + 1


def test_the_table_with_a_longer_max_length_keeps_every_sentence(tmp_path):
    ids, vectors = t5_sentence_table(8, fakes.write_fake_t5_cache(tmp_path / "embeds.pkl"))
    assert ids.shape == (3, 8) and vectors.shape == (3, 8, 6) and ids[2].all()


def test_the_table_of_a_scalar_id_sentence(tmp_path):
    path = tmp_path / "embeds.pkl"
    path.write_bytes(pickle.dumps(({"stop": 7, "<pad>": 0}, {"stop": np.ones(3), "<pad>": np.zeros(3)}, {})))
    ids, vectors = t5_sentence_table(2, path)
    assert ids.tolist() == [[7, 0]] and vectors.tolist() == [[[1, 1, 1], [0, 0, 0]]]


def test_the_table_needs_a_sentence_that_fits(tmp_path):
    with pytest.raises(ValueError, match="No cached instruction has at most max_length=1 ids"):
        t5_sentence_table(1, fakes.write_fake_t5_cache(tmp_path / "embeds.pkl"))


def test_the_table_needs_a_vector_per_id(tmp_path):
    path = tmp_path / "embeds.pkl"
    path.write_bytes(pickle.dumps(({"go left": np.array([1, 2])}, {"go left": np.zeros((3, 4))}, {})))
    with pytest.raises(ValueError, match="'go left' has 2 ids but 3 T5 vectors"):
        t5_sentence_table(4, path)


def test_the_table_reads_multi_object_fetchs_cache_by_default(monkeypatch, tmp_path):
    package = tmp_path / "language"
    package.mkdir()
    (package / "__init__.py").write_text("")
    fakes.write_fake_t5_cache(package / "embeds.pkl")
    spec = importlib.util.spec_from_file_location("multi_object_fetch.language", package / "__init__.py")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    assert t5_sentence_table(4)[0].shape == (2, 4)
