"""modeling/sold/language.py and grounding.py: the instruction encoder and text-as-query grounding (S5a)."""

import pickle
import pytest
from sold.modeling.sold.grounding import GroundingBlock, TextSlotCrossAttention
from sold.modeling.sold.language import InstructionEncoder, key_padding
from sold.modeling.sold.prediction import GaussianPredictor, Predictor, ScalarPredictor, TwoHotPredictor
from sold.utils.visualizations import get_attention_weights, get_grounding_weights, visualize_grounding
from tests import fakes
import torch

INSTRUCTIONS = torch.tensor([[352, 646, 0, 0], [352, 12, 8, 269]])
LANGUAGE = {"max_length": 4, "embed_dim": 6, "vocab_size": 1000}


def _encoder(**overrides):
    return InstructionEncoder(**({"token_dim": 8, "num_heads": 2, "hidden_dim": 16} | LANGUAGE | overrides))


def _predictor(cls=Predictor, language=LANGUAGE, **overrides):
    kwargs = dict(max_episode_steps=6, num_slots=3, slot_dim=4, token_dim=8, num_heads=2, num_layers=2, hidden_dim=16)
    if cls is Predictor:
        kwargs["output_dim"] = 5
    if cls is GaussianPredictor:
        kwargs |= dict(output_dim=2, lower_bound=-torch.ones(2), upper_bound=torch.ones(2))
    return cls(**(kwargs | overrides), language=language)


# ---------------------------------------------------------------------------------- encoder
def test_key_padding_keeps_the_first_word():
    padding = torch.tensor([[False, True, True], [True, True, True]])
    assert key_padding(padding).tolist() == [[False, True, True], [False, True, True]]


def test_encoder_gives_word_tokens_and_the_padding():
    words, padding = _encoder()(INSTRUCTIONS)
    assert words.shape == (2, 4, 8) and torch.isfinite(words).all()
    assert padding.tolist() == [[False, False, True, True], [False, False, False, False]]


def test_encoder_words_ignore_the_padded_positions():
    encoder = _encoder(num_layers=2)
    words, _ = encoder(INSTRUCTIONS[:1])
    with torch.no_grad():
        encoder.positions[2:] += 5.0  # Changes only the padded positions' tokens.
    changed, _ = encoder(INSTRUCTIONS[:1])
    assert torch.allclose(changed[:, :2], words[:, :2], atol=1e-6) and not torch.allclose(changed[:, 2:], words[:, 2:])


def test_encoder_reads_word_order():
    words, _ = _encoder()(torch.tensor([[352, 646, 0, 0], [646, 352, 0, 0]]))
    assert not torch.allclose(words[0, :2].mean(0), words[1, :2].mean(0), atol=1e-4)


def test_encoder_of_padding_only_is_finite():
    words, padding = _encoder()(torch.zeros(1, 4, dtype=torch.long))
    assert torch.isfinite(words).all() and padding.all()


def test_encoder_checks_the_instruction_length():
    with pytest.raises(ValueError, match="Expected instructions of 4 ids, got 3"):
        _encoder()(INSTRUCTIONS[:, :3])


def test_encoder_learns_the_embeddings_of_the_words_it_reads():
    encoder = _encoder()
    encoder(INSTRUCTIONS)[0].sum().backward()
    gradients = encoder.embedding.weight.grad.abs().sum(1)
    assert gradients[[352, 646, 12, 8, 269]].gt(0).all() and gradients[0] == 0 and gradients[1] == 0


# ---------------------------------------------------------------------------------- grounding
def _grounding(num_layers=1):
    return TextSlotCrossAttention(token_dim=8, num_heads=2, hidden_dim=16, num_layers=num_layers)


def _inputs(batch=2, steps=5, num_slots=3):
    words, padding = _encoder()(INSTRUCTIONS[:batch])
    return torch.randn(batch, steps, num_slots, 8), words.detach(), padding


def test_grounding_shapes_and_attention_rows():
    slot_tokens, words, padding = _inputs()
    grounded, attention = _grounding(num_layers=2)(slot_tokens, words, padding, return_attention=True)
    assert grounded.shape == (2, 5, 8) and attention.shape == (2, 5, 4, 4)  # Three slots and the null token.
    assert torch.allclose(attention.sum(-1), torch.ones(2, 5, 4))
    assert _grounding()(slot_tokens, words, padding)[1] is None


def test_grounding_starts_as_the_average_of_the_instructions_words():
    slot_tokens, words, padding = _inputs()
    grounded, _ = _grounding()(slot_tokens, words, padding)
    expected = torch.stack([words[0, :2].mean(0), words[1].mean(0)])  # Without the first instruction's padding.
    assert torch.allclose(grounded, expected.unsqueeze(1).expand(-1, 5, -1), atol=1e-6)


def _trained_grounding():
    """A grounding whose output projections are no longer zero, so that the slots matter."""
    grounding = _grounding()
    torch.manual_seed(3)
    for parameter in grounding.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    return grounding


def test_grounding_of_a_step_reads_only_that_steps_slots():
    grounding = _trained_grounding()
    slot_tokens, words, padding = _inputs()
    grounded, _ = grounding(slot_tokens, words, padding)
    changed = slot_tokens.clone()
    changed[:, 2] += 1.0
    regrounded, _ = grounding(changed, words, padding)
    assert torch.allclose(regrounded[:, [0, 1, 3, 4]], grounded[:, [0, 1, 3, 4]], atol=1e-6)
    assert not torch.allclose(regrounded[:, 2], grounded[:, 2])


def test_grounding_ignores_the_padded_words():
    grounding = _trained_grounding()
    slot_tokens, words, padding = _inputs()
    grounded, _ = grounding(slot_tokens, words, padding)
    changed = words.clone()
    changed[0, 2:] += 3.0  # The first instruction's padding.
    regrounded, _ = grounding(slot_tokens, changed, padding)
    assert torch.allclose(regrounded, grounded, atol=1e-5)


def test_grounding_of_padding_only_is_zero():
    slot_tokens, words, _ = _inputs()
    grounded, _ = _trained_grounding()(slot_tokens, words, torch.ones(2, 4, dtype=torch.bool))
    assert torch.equal(grounded, torch.zeros_like(grounded))


def test_words_attend_to_the_slot_that_matches_them():
    block = GroundingBlock(token_dim=4, num_heads=1, hidden_dim=8)
    with torch.no_grad():  # Queries and keys are the normalized tokens themselves, sharply scaled.
        block.cross_attention.in_proj_weight.copy_(torch.cat([10 * torch.eye(4), 10 * torch.eye(4), torch.eye(4)]))
        block.cross_attention.in_proj_bias.zero_()
    slots = torch.eye(4)[:3].unsqueeze(0)  # Three slots along the first three axes.
    keys = torch.cat((slots, torch.full((1, 1, 4), 0.5)), dim=1)  # And a null token.
    words = torch.eye(4)[[2, 0]].unsqueeze(0)  # Words like the third and the first slot.
    _, weights = block.ground(block.attend_words(words, torch.zeros(1, 2, dtype=torch.bool)), keys, need_weights=True)
    assert weights[0].argmax(-1).tolist() == [2, 0]


# ---------------------------------------------------------------------------------- heads
def test_predictor_without_language_is_unchanged():
    torch.manual_seed(0)
    plain = _predictor(language=None)
    assert plain.instruction_encoder is None and plain.slot_aggregation_transformer.grounding is None
    assert not any("instruction" in key or "grounding" in key for key in plain.state_dict())
    slots = torch.randn(2, 4, 3, 4)
    assert plain(slots).shape == (2, 4, 5)


def test_predictor_with_language_reads_the_instruction():
    predictor = _predictor()
    slots = torch.randn(2, 4, 3, 4)
    out = predictor(slots, instruction=INSTRUCTIONS)
    swapped = predictor(slots, instruction=INSTRUCTIONS.flip(0))
    assert out.shape == (2, 4, 5) and not torch.allclose(out, swapped)
    assert any(key.startswith("instruction_encoder.") for key in predictor.state_dict())
    assert any(key.startswith("slot_aggregation_transformer.grounding.") for key in predictor.state_dict())


def test_predictor_with_language_is_causal_and_index_equals_full():
    predictor = _predictor()
    for parameter in predictor.slot_aggregation_transformer.grounding.parameters():
        torch.nn.init.normal_(parameter, std=0.3)  # Let the slots reach the grounding.
    slots = torch.randn(2, 6, 3, 4)
    full = predictor(slots, instruction=INSTRUCTIONS)
    changed = slots.clone()
    changed[:, 4:] += 1.0
    assert torch.allclose(predictor(changed, instruction=INSTRUCTIONS)[:, :4], full[:, :4], atol=1e-5)
    at_two = predictor(slots, index=torch.tensor([2]), instruction=INSTRUCTIONS)
    assert torch.allclose(at_two, full[:, 2:3], atol=1e-5)


def test_predictor_with_register_tokens_and_language():
    predictor = _predictor(num_register_tokens=2)
    assert predictor(torch.randn(1, 3, 3, 4), instruction=INSTRUCTIONS[:1]).shape == (1, 3, 5)


def test_predictor_settings_of_the_language():
    predictor = _predictor(language=LANGUAGE | {"num_layers": 2, "grounding_layers": 3})
    assert len(predictor.instruction_encoder.layers) == 2
    assert len(predictor.slot_aggregation_transformer.grounding.blocks) == 3


def test_predictor_rejects_unknown_language_settings():
    with pytest.raises(ValueError, match=r"Unknown language settings \['num_heads'\]"):
        _predictor(language=LANGUAGE | {"num_heads": 4})


def test_predictor_needs_an_instruction_per_sequence():
    with pytest.raises(ValueError, match=r"an instruction per sequence \(3\), got 2"):
        _predictor()(torch.randn(3, 2, 3, 4), instruction=INSTRUCTIONS)


def test_predictor_with_language_compiles_without_graph_breaks(aot_eager):
    predictor = _predictor(GaussianPredictor)
    slots, index = torch.randn(2, 6, 3, 4), torch.tensor([3])
    compiled = torch.compile(
        lambda slots, index, ids: predictor(slots, index=index, instruction=ids).mean, fullgraph=True
    )
    assert torch.allclose(
        compiled(slots, index, INSTRUCTIONS), predictor(slots, index=index, instruction=INSTRUCTIONS).mean, atol=1e-5
    )


def test_predictor_with_language_under_bfloat16_autocast():
    predictor = _predictor(TwoHotPredictor, num_bins=7)
    slots = torch.randn(2, 3, 3, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = Predictor.forward(predictor, slots, instruction=INSTRUCTIONS)
        dist = predictor(slots, instruction=INSTRUCTIONS)
    assert logits.dtype == torch.bfloat16 and torch.isfinite(dist.mean).all()
    assert torch.allclose(logits.float(), Predictor.forward(predictor, slots, instruction=INSTRUCTIONS), atol=0.1)


def test_predictor_instruction_errors():
    slots = torch.randn(1, 3, 3, 4)
    with pytest.raises(ValueError, match="built with language, but got no instruction"):
        _predictor()(slots)
    with pytest.raises(ValueError, match="built without language, but got an instruction"):
        _predictor(language=None)(slots, instruction=INSTRUCTIONS[:1])


def test_slot_aggregation_transformer_needs_words_exactly_with_grounding():
    transformer = _predictor().slot_aggregation_transformer
    with pytest.raises(ValueError, match="goes with a grounding module"):
        transformer(torch.randn(1, 3, 3, 4))
    words, padding = _encoder()(INSTRUCTIONS[:1])
    with pytest.raises(ValueError, match="goes with a grounding module"):
        _predictor(language=None).slot_aggregation_transformer(torch.randn(1, 3, 3, 4), words=words, padding=padding)
    with pytest.raises(ValueError, match="goes with a grounding module"):
        transformer(torch.randn(1, 3, 3, 4), words=words)


@pytest.mark.parametrize("cls", [ScalarPredictor, GaussianPredictor, TwoHotPredictor])
def test_distribution_predictors_pass_the_instruction(cls):
    predictor = _predictor(cls, **({"num_bins": 7} if cls is TwoHotPredictor else {}))
    slots = torch.randn(2, 3, 3, 4)
    dist = predictor(slots, instruction=INSTRUCTIONS)
    assert torch.isfinite(dist.mean).all()
    assert not torch.allclose(dist.mean, predictor(slots, instruction=INSTRUCTIONS.flip(0)).mean)


def test_attention_weights_with_an_instruction():
    predictor = _predictor()
    weights = get_attention_weights(predictor, torch.randn(1, 4, 3, 4), INSTRUCTIONS[:1])
    assert weights.shape == (4, 3) and weights.max() == pytest.approx(1.0)


def test_grounding_figure_shows_each_words_attention_over_the_slots():
    predictor = _predictor()
    weights = get_grounding_weights(predictor, torch.randn(1, 4, 3, 4), INSTRUCTIONS[:1])
    assert weights.shape == (4, 2, 4)  # Steps, the instruction's two words, three slots and the null token.
    assert torch.allclose(weights.sum(-1), torch.ones(4, 2))
    figure = visualize_grounding(weights, torch.rand(4, 3, 3, 10, 10), cell_size=5)
    assert figure.shape == (3, 3 * 5 + 2 * 2, 4 * (4 * 5 + 2) + 2) and 0 <= figure.min() and figure.max() <= 1


# ---------------------------------------------------------------------------------- frozen T5 embeddings
@pytest.fixture
def t5_cache(tmp_path):
    return str(fakes.write_fake_t5_cache(tmp_path / "embeds.pkl"))


def test_t5_embeddings_are_the_cached_encoder_outputs(t5_cache):
    encoder = _encoder(embeddings="t5", cache_path=t5_cache)
    vectors = encoder.embed(INSTRUCTIONS)
    assert vectors.shape == (2, 4, 6) and vectors[0, :2, 0].tolist() == [1, 11] and not vectors[0, 2:].any()
    assert vectors[1, :, 0].tolist() == [101, 111, 121, 131]
    words, padding = encoder(INSTRUCTIONS)
    assert (
        words.shape == (2, 4, 8) and torch.isfinite(words).all() and padding[0].tolist() == [False, False, True, True]
    )


def test_t5_embeddings_are_frozen_and_not_in_checkpoints(t5_cache):
    encoder = _encoder(embeddings="t5", cache_path=t5_cache)
    assert encoder.embedding is None and not any(isinstance(m, torch.nn.Embedding) for m in encoder.modules())
    assert not {"sentence_ids", "sentence_vectors"} & set(encoder.state_dict())
    encoder(INSTRUCTIONS)[0].sum().backward()
    assert encoder.projection.weight.grad.abs().sum() > 0 and encoder.sentence_vectors.grad is None


def test_t5_embeddings_need_a_cached_instruction(t5_cache):
    with pytest.raises(ValueError, match=r"The instruction \[352, 7, 0, 0\] is not among the cached T5 sentences"):
        _encoder(embeddings="t5", cache_path=t5_cache)(torch.tensor([[352, 646, 0, 0], [352, 7, 0, 0]]))


def test_t5_embeddings_compile_without_graph_breaks(t5_cache, aot_eager):
    encoder = _encoder(embeddings="t5", cache_path=t5_cache)
    compiled = torch.compile(lambda ids: encoder(ids)[0], fullgraph=True)
    assert torch.allclose(compiled(INSTRUCTIONS), encoder(INSTRUCTIONS)[0], atol=1e-5)
    unknown = compiled(torch.tensor([[352, 646, 0, 0], [352, 7, 0, 0]]))  # Compiled code cannot raise: NaN instead.
    assert torch.isfinite(unknown[0]).all() and torch.isnan(unknown[1]).all()


def test_t5_checkpoints_must_match_the_cache(t5_cache, tmp_path):
    state = _encoder(embeddings="t5", cache_path=t5_cache).state_dict()
    assert "table_checksum" in state
    _encoder(embeddings="t5", cache_path=t5_cache).load_state_dict(state)
    other = fakes.write_fake_t5_cache(tmp_path / "other.pkl")
    with open(other, "rb") as file:
        caches = pickle.load(file)
    caches[1]["go left"] = caches[1]["go left"] + 1  # The same sentences, other vectors.
    with open(other, "wb") as file:
        pickle.dump(caches, file)
    with pytest.raises(ValueError, match="T5 cache differs from the one the checkpoint was trained with"):
        _encoder(embeddings="t5", cache_path=str(other)).load_state_dict(state)
    _encoder().load_state_dict(_encoder().state_dict())  # Learned embeddings have no table.


def test_unknown_embeddings_are_rejected():
    with pytest.raises(ValueError, match="Unknown embeddings 'bert'"):
        _encoder(embeddings="bert")


def test_predictor_with_t5_embeddings_reads_the_instruction(t5_cache):
    predictor = _predictor(language=LANGUAGE | {"embeddings": "t5", "cache_path": t5_cache})
    slots = torch.randn(2, 4, 3, 4)
    assert not torch.allclose(
        predictor(slots, instruction=INSTRUCTIONS), predictor(slots, instruction=INSTRUCTIONS.flip(0))
    )
