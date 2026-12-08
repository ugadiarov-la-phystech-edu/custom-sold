"""scripts/convert_slotformer_savi.py: SlotFormer's SOLD_SAVi checkpoints as SOLD autoencoder checkpoints."""

import hydra
import json
import pytest
from scripts import convert_slotformer_savi as convert
from sold.modeling.autoencoder.savi.predictor import ActionConditionalTransformerPredictor, TransformerPredictor
from sold.train_autoencoder import load_autoencoder
import torch

# A toy version of SlotFormer's params.json for SOLD_SAVi (the Language-Table one: 6 slots of 128, 64-channel CNNs).
PARAMS = {
    "model": "SOLD_SAVi",
    "resolution": [12, 16],
    "lr": 1e-05,
    "slot_dict": {"num_slots": 3, "slot_size": 8, "slot_mlp_size": 12, "num_iterations": 2},
    "sold_dict": {"channels": [4, 4], "feature_dim": 6, "num_heads": 2, "predictor_mlp_size": 10},
    "enc_dict": {"enc_channels": [3, 4, 4], "enc_ks": 3, "enc_out_channels": 6},
    "dec_dict": {"dec_channels": [8, 4, 4], "dec_ks": 5},
    "pred_dict": {"pred_norm_first": True},  # SlotFormer's own predictor: not used by SOLD_SAVi.
}


def export(tmp_path, params=PARAMS, action_conditional=False, action_dim=2, bare=False, seed=0):
    """A SlotFormer checkpoint (model_7.pth; with bare, only its state_dict) and its params.json in tmp_path, from a
    randomly initialized SAVi."""
    torch.manual_seed(seed)
    savi = convert.build_savi(params, action_dim=action_dim, action_conditional=action_conditional)
    for parameter in savi.parameters():  # Not the initialization's structure (e.g. zero biases).
        parameter.data.normal_(0.0, 0.3)
    state_dict = {f"savi.{key}": value for key, value in savi.state_dict().items()}
    source = state_dict if bare else {"state_dict": state_dict, "epoch": 7, "it": 1234, "opt_state_dict": {}}
    torch.save(source, tmp_path / "model_7.pth")
    (tmp_path / "params.json").write_text(json.dumps(params))
    return savi.eval(), tmp_path / "model_7.pth"


def reconstructions(savi, seed=1, action_dim=2):
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand(2, 4, 3, *savi.decoder.image_size, generator=generator)
    actions = torch.rand(2, 4, action_dim, generator=generator)
    with torch.no_grad():
        return savi(images, actions)["reconstructions"]


def test_the_checkpoint_loads_as_sold_loads_autoencoders(tmp_path):
    source, model = export(tmp_path)
    output = tmp_path / "out" / "latest.ckpt"
    assert convert.main([str(model), str(output)]) == 0  # params.json next to the model.
    # As configs/train_sold.yaml's model.autoencoder instantiates it.
    savi = hydra.utils.instantiate(
        {"_target_": "sold.train_autoencoder.load_autoencoder", "checkpoint_path": str(output)}
    ).eval()
    assert torch.equal(reconstructions(savi), reconstructions(source))
    assert (savi.num_slots, savi.slot_dim, savi.decoder.image_size) == (3, 8, (12, 16))
    assert (savi.corrector.num_initial_iterations, savi.corrector.num_iterations) == (2, 2)
    assert type(savi.predictor) is TransformerPredictor
    checkpoint = torch.load(output, map_location="cpu", weights_only=False)
    assert (checkpoint["epoch"], checkpoint["global_step"]) == (7, 1234)
    assert checkpoint["slotformer"] == {"source": str(model), "params": PARAMS}
    assert checkpoint["hyper_parameters"]["optimizer"].keywords == {"lr": 1e-05}


def test_initial_iterations_and_action_conditional_predictors(tmp_path):
    source, model = export(tmp_path, action_conditional=True, action_dim=3)
    output = tmp_path / "latest.ckpt"
    params = tmp_path / "params.json"
    args = [str(model), str(output), "--params", str(params), "--initial-iterations", "3"]  # action_dim from weights.
    assert convert.main(args) == 0
    savi = load_autoencoder(str(output)).eval()
    assert type(savi.predictor) is ActionConditionalTransformerPredictor
    assert (savi.corrector.num_initial_iterations, savi.corrector.num_iterations) == (3, 2)
    source.corrector.num_initial_iterations = 3  # The same weights, run as the converted model runs them.
    assert torch.equal(reconstructions(savi, action_dim=3), reconstructions(source, action_dim=3))
    with pytest.raises(ValueError, match="trained with 3-dimensional actions, not 2"):
        convert.main([str(model), str(output), "--action-dim", "2", "--force"])


def test_a_bare_state_dict_converts(tmp_path):
    source, model = export(tmp_path, bare=True)
    output = tmp_path / "latest.ckpt"
    assert convert.main([str(model), str(output)]) == 0
    assert torch.equal(reconstructions(load_autoencoder(str(output)).eval()), reconstructions(source))
    checkpoint = torch.load(output, map_location="cpu", weights_only=False)
    assert (checkpoint["epoch"], checkpoint["global_step"]) == (None, None)


def test_the_checkpoint_gets_a_new_files_permissions(tmp_path):
    _, model = export(tmp_path)
    (tmp_path / "reference").touch()  # Created with the umask, as an ordinary new file.
    output = tmp_path / "latest.ckpt"
    assert convert.main([str(model), str(output)]) == 0
    assert output.stat().st_mode == (tmp_path / "reference").stat().st_mode


def test_an_existing_output_is_overwritten_only_with_force(tmp_path):
    _, model = export(tmp_path)
    output = tmp_path / "latest.ckpt"
    output.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="--force"):
        convert.main([str(model), str(output)])
    assert output.read_bytes() == b"keep"
    assert convert.main([str(model), str(output), "--force"]) == 0
    load_autoencoder(str(output))


@pytest.mark.parametrize(
    "change, error, match",
    [
        ({"model": "SAVi"}, ValueError, "SOLD_SAVi"),
        ({"slot_dict": {**PARAMS["slot_dict"], "slot_mlp_size": 16}}, RuntimeError, "size mismatch"),
        (
            {"sold_dict": {**PARAMS["sold_dict"], "channels": [4, 4, 4]}},
            ValueError,
            r"enc_dict.enc_channels=\[3, 4, 4\]",
        ),
        ({"enc_dict": {**PARAMS["enc_dict"], "enc_out_channels": 7}}, ValueError, "enc_out_channels=7 .expected 6."),
        ({"dec_dict": {**PARAMS["dec_dict"], "dec_channels": [6, 4, 4]}}, ValueError, "dec_channels"),
        (
            {"sold_dict": {**PARAMS["sold_dict"], "pre_norm": True}},
            ValueError,
            r"Unknown sold_dict settings \['pre_norm'\]",
        ),
    ],
)
def test_parameters_that_do_not_describe_the_weights_are_refused(tmp_path, change, error, match):
    _, model = export(tmp_path)
    (tmp_path / "params.json").write_text(json.dumps(PARAMS | change))
    output = tmp_path / "latest.ckpt"
    with pytest.raises(error, match=match):
        convert.main([str(model), str(output)])
    assert not output.exists()


@pytest.mark.parametrize(
    "source, match",
    [
        ({"state_dict": {"encoder.weight": torch.zeros(1)}}, "state_dict of 'savi.' weights"),
        ({"epoch": 3}, "state_dict of 'savi.' weights"),
        ({"state_dict": {"savi.a": torch.zeros(1), "other.weight": torch.zeros(1)}}, r"also got \['other.weight'\]"),
    ],
)
def test_checkpoints_without_only_savi_weights_are_refused(tmp_path, source, match):
    torch.save(source, tmp_path / "model.pth")
    (tmp_path / "params.json").write_text(json.dumps(PARAMS))
    with pytest.raises(ValueError, match=match):
        convert.main([str(tmp_path / "model.pth"), str(tmp_path / "latest.ckpt")])


def test_a_checkpoint_that_does_not_reproduce_the_model_is_refused(tmp_path, monkeypatch):
    _, model = export(tmp_path)
    original = convert.load_autoencoder

    def perturbed(path):
        savi = original(path)
        with torch.no_grad():
            savi.initializer.initial_slots.add_(1.0)
        return savi

    monkeypatch.setattr(convert, "load_autoencoder", perturbed)
    output = tmp_path / "out" / "latest.ckpt"
    output.parent.mkdir()
    output.write_bytes(b"the previous checkpoint")
    with pytest.raises(RuntimeError, match="does not load back"):
        convert.main([str(model), str(output), "--force"])
    assert output.read_bytes() == b"the previous checkpoint"  # Not replaced, and no temporary file left behind.
    assert [path.name for path in output.parent.iterdir()] == ["latest.ckpt"]
