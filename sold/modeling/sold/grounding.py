from sold.modeling.sold.language import key_padding
import torch
import torch.nn as nn
import torch.nn.functional as F


class GroundingBlock(nn.Module):
    """One pre-norm block of TextSlotCrossAttention: self-attention among the words, cross-attention from the words to
    the slots (and the null token), and an MLP. The three output projections start at zero, so the block starts as the
    identity on the words."""

    def __init__(self, token_dim: int, num_heads: int, hidden_dim: int) -> None:
        super().__init__()
        self.word_norm = nn.RMSNorm(token_dim)
        self.self_attention = nn.MultiheadAttention(token_dim, num_heads, batch_first=True)
        self.query_norm = nn.RMSNorm(token_dim)
        self.slot_norm = nn.RMSNorm(token_dim)
        self.cross_attention = nn.MultiheadAttention(token_dim, num_heads, batch_first=True)
        self.mlp_norm = nn.RMSNorm(token_dim)
        self.linear1 = nn.Linear(token_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, token_dim)
        for projection in (self.self_attention.out_proj, self.cross_attention.out_proj, self.linear2):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def attend_words(self, words: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        """Self-attention among the words (batch, length, d); padding (batch, length) marks the padded words."""
        x = self.word_norm(words)
        return words + self.self_attention(x, x, x, key_padding_mask=key_padding(padding), need_weights=False)[0]

    def ground(
        self, words: torch.Tensor, keys: torch.Tensor, need_weights: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """words (batch, length, d) attend to keys (batch, num_keys, d), then the MLP. Returns the words and, with
        need_weights, the head-averaged cross-attention weights (batch, length, num_keys)."""
        keys = self.slot_norm(keys)
        attended, weights = self.cross_attention(self.query_norm(words), keys, keys, need_weights=need_weights)
        words = words + attended
        return words + self.linear2(F.silu(self.linear1(self.mlp_norm(words)))), weights


class TextSlotCrossAttention(nn.Module):
    """Text as query (MULTIMODAL_SOLD_PROPOSAL.md, S5a): at every time step, the instruction's words attend over the
    step's slot tokens and a learned null token (for words that name no object), and the grounded words are averaged
    over the instruction's length into one vector per step, g (batch, time, d), which the slot aggregation transformer
    adds to the step's output token. At initialization g is the average of the encoded words: the output token starts
    conditioned on the instruction alone (like adding a pooled instruction, S0), not without it. An instruction of
    padding only gives g = 0 (StaticInstruction never produces one)."""

    def __init__(self, token_dim: int, num_heads: int, hidden_dim: int, num_layers: int = 1) -> None:
        super().__init__()
        self.null_token = nn.Parameter(torch.empty(1, 1, token_dim))
        nn.init.normal_(self.null_token, std=0.02)
        self.blocks = nn.ModuleList(GroundingBlock(token_dim, num_heads, hidden_dim) for _ in range(num_layers))

    def forward(
        self, slot_tokens: torch.Tensor, words: torch.Tensor, padding: torch.Tensor, return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """slot_tokens (batch, time, num_slots, d); words (batch, length, d) and padding (batch, length), the same at
        every step. Returns g (batch, time, d) and, with return_attention, the last block's word-to-key attention
        (batch, time, length, num_slots + 1), the null token last."""
        batch_size, sequence_length, num_slots, token_dim = slot_tokens.shape
        length = words.shape[1]
        null = self.null_token.expand(batch_size * sequence_length, 1, token_dim)
        keys = torch.cat((slot_tokens.reshape(batch_size * sequence_length, num_slots, token_dim), null), dim=1)
        # The words are the same at every step until they meet the slots: the first self-attention runs once.
        words = self.blocks[0].attend_words(words, padding)
        words = words.unsqueeze(1).expand(-1, sequence_length, -1, -1).reshape(-1, length, token_dim)
        padding = padding.unsqueeze(1).expand(-1, sequence_length, -1).reshape(-1, length)
        weights = None
        for index, block in enumerate(self.blocks):
            if index > 0:
                words = block.attend_words(words, padding)
            words, weights = block.ground(words, keys, need_weights=return_attention)
        keep = (~padding).unsqueeze(-1).to(words.dtype)
        grounded = (words * keep).sum(1) / keep.sum(1).clamp(min=1)
        attention = None if weights is None else weights.reshape(batch_size, sequence_length, length, num_slots + 1)
        return grounded.reshape(batch_size, sequence_length, token_dim), attention
