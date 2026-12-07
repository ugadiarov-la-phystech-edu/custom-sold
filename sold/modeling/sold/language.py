import numpy as np
import os
from sold.utils.t5_cache import t5_sentence_table
import torch
import torch.nn as nn
import torch.nn.functional as F

T5_VOCAB_SIZE = 32128  # Rows of T5's embedding matrix; static instructions are T5 token ids (sold.envs.wrappers).


def key_padding(padding: torch.Tensor) -> torch.Tensor:
    """padding (..., length) as an attention key mask that always keeps the first word, so that even an instruction
    of padding only gives finite attention."""
    return torch.cat((torch.zeros_like(padding[..., :1]), padding[..., 1:]), dim=-1)


class WordLayer(nn.Module):
    """A pre-norm transformer layer among the words of instructions, whose keys exclude the padding."""

    def __init__(self, token_dim: int, num_heads: int, hidden_dim: int) -> None:
        super().__init__()
        self.attention_norm = nn.RMSNorm(token_dim)
        self.attention = nn.MultiheadAttention(token_dim, num_heads, batch_first=True)
        self.mlp_norm = nn.RMSNorm(token_dim)
        self.linear1 = nn.Linear(token_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, token_dim)

    def forward(self, words: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        x = self.attention_norm(words)
        words = words + self.attention(x, x, x, key_padding_mask=key_padding(padding), need_weights=False)[0]
        return words + self.linear2(F.silu(self.linear1(self.mlp_norm(words))))


EMBEDDINGS = ("learned", "t5")


class InstructionEncoder(nn.Module):
    """Encodes instructions, T5 ids (batch_size, max_length) padded with 0, into word tokens (batch_size, max_length,
    token_dim): word embeddings, projected, plus learned positions, then num_layers WordLayers. Returns the tokens and
    the padding mask (True at padding).

    embeddings: "learned", an embedding of embed_dim per T5 id, or "t5", the frozen T5-small encoder outputs of the
    whole sentence cached at cache_path (multi_object_fetch's language/embeds.pkl by default, or e.g. a package's file
    pkg://language_table/language/block4_block2block_t5.pkl), contextual: the same
    word differs between sentences. With "t5", only the cached instructions of at most max_length ids can be encoded.
    """

    def __init__(
        self,
        token_dim: int,
        max_length: int,
        num_heads: int,
        hidden_dim: int,
        vocab_size: int = T5_VOCAB_SIZE,
        embed_dim: int = 32,
        num_layers: int = 1,
        embeddings: str = "learned",
        cache_path: str | os.PathLike | None = None,
    ) -> None:
        super().__init__()
        if embeddings not in EMBEDDINGS:
            raise ValueError(f"Unknown embeddings {embeddings!r}; expected one of {EMBEDDINGS}.")
        self.max_length = max_length
        self.embedding: nn.Embedding | None = None
        if embeddings == "learned":
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        else:  # Frozen and rebuilt from the cache, so not in checkpoints.
            ids, vectors = t5_sentence_table(max_length, cache_path)
            self.register_buffer("sentence_ids", torch.from_numpy(ids), persistent=False)
            self.register_buffer("sentence_vectors", torch.from_numpy(vectors), persistent=False)
            # In checkpoints instead of the table: loading checks that the cache has not changed.
            checksum = [float(ids.sum()), float(vectors.astype(np.float64).sum())]
            self.register_buffer("table_checksum", torch.tensor(checksum, dtype=torch.float64))
            embed_dim = vectors.shape[-1]
        self.projection = nn.Linear(embed_dim, token_dim)
        self.positions = nn.Parameter(torch.empty(max_length, token_dim))
        nn.init.normal_(self.positions, std=0.02)
        self.layers = nn.ModuleList(WordLayer(token_dim, num_heads, hidden_dim) for _ in range(num_layers))
        self.norm = nn.RMSNorm(token_dim)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if ids.shape[-1] != self.max_length:
            raise ValueError(f"Expected instructions of {self.max_length} ids, got {ids.shape[-1]}.")
        padding = ids == 0
        words = self.projection(self.embed(ids)) + self.positions
        for layer in self.layers:
            words = layer(words, padding)
        return self.norm(words), padding

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """The word embeddings (batch_size, max_length, embed_dim) of instructions."""
        if self.embedding is not None:
            return self.embedding(ids)
        match = (ids.unsqueeze(1) == self.sentence_ids.unsqueeze(0)).all(-1)  # (batch_size, num_sentences)
        found = match.any(-1)
        if not torch.compiler.is_compiling() and not found.all():  # Eager only: no graph break when compiled.
            raise ValueError(f"The instruction {ids[~found][0].tolist()} is not among the cached T5 sentences.")
        vectors = self.sentence_vectors[match.int().argmax(-1)]
        return torch.where(found[:, None, None], vectors, torch.nan)  # Compiled, a missing sentence gives NaN losses.

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):  # type: ignore[no-untyped-def]
        key = prefix + "table_checksum"
        if hasattr(self, "table_checksum") and key in state_dict:
            if not torch.allclose(state_dict[key].to(self.table_checksum), self.table_checksum):
                raise ValueError("The T5 cache differs from the one the checkpoint was trained with.")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
