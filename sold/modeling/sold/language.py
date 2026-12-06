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


class InstructionEncoder(nn.Module):
    """Encodes instructions, T5 ids (batch_size, max_length) padded with 0, into word tokens (batch_size, max_length,
    token_dim): learned embeddings and positions, then num_layers WordLayers. Returns the tokens and the padding mask
    (True at padding)."""

    def __init__(
        self,
        token_dim: int,
        max_length: int,
        num_heads: int,
        hidden_dim: int,
        vocab_size: int = T5_VOCAB_SIZE,
        embed_dim: int = 32,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.max_length = max_length
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.projection = nn.Linear(embed_dim, token_dim)
        self.positions = nn.Parameter(torch.empty(max_length, token_dim))
        nn.init.normal_(self.positions, std=0.02)
        self.layers = nn.ModuleList(WordLayer(token_dim, num_heads, hidden_dim) for _ in range(num_layers))
        self.norm = nn.RMSNorm(token_dim)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if ids.shape[-1] != self.max_length:
            raise ValueError(f"Expected instructions of {self.max_length} ids, got {ids.shape[-1]}.")
        padding = ids == 0
        words = self.projection(self.embedding(ids)) + self.positions
        for layer in self.layers:
            words = layer(words, padding)
        return self.norm(words), padding
