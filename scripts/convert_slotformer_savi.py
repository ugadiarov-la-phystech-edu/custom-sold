"""Convert a SAVi trained by SlotFormer's SOLD_SAVi wrapper (SOLD's SAVi modules, trained in the SlotFormer code base)
into an AutoencoderModule checkpoint that SOLD loads (model.autoencoder.checkpoint_path, i.e.
sold.train_autoencoder.load_autoencoder).

    python -m scripts.convert_slotformer_savi MODEL_PTH OUTPUT_CKPT [--params PARAMS_JSON] [--action-dim N]
                                              [--initial-iterations N] [--force]

MODEL_PTH is SlotFormer's checkpoint ({"state_dict": the SAVi's weights under "savi.", "epoch", "it", optimizer
states...}, or the bare state_dict), loaded without unpickling objects; PARAMS_JSON (by default params.json next to it)
its training parameters. The SAVi is rebuilt from them: slot_dict (slots, their size and MLP size, iterations),
sold_dict (SOLD's encoder/decoder channels, feature size, predictor heads and MLP size), enc_dict/dec_dict (kernel
sizes) and resolution (the frames' size, which is the size SOLD's environment must give). The CNNs have stride 1, as in
SOLD's configs/autoencoder/savi.yaml. The corrector runs slot_dict's num_iterations on every frame, the first included
(SOLD's own configs use more on the first frame; see --initial-iterations). The predictor is SOLD's TransformerPredictor
(post-norm, as SOLD_SAVi builds it; SlotFormer's own pred_dict does not apply), or the action-conditional one if the
weights have an action embedding, whose size then gives action_dim; otherwise action_dim is the environment's (2 for
Language-Table). params.json's other descriptions of these layers (enc_dict/dec_dict channels) must agree, sold_dict
may hold no other settings, and the weights must load strictly; choices that change no weight shapes are only as
checked as params.json records them.

The output holds what load_from_checkpoint needs (the weights and the hyperparameters: the SAVi and an Adam factory with
SlotFormer's learning rate), the source's epoch and step, and the source path and parameters under "slotformer"; it
cannot resume train_autoencoder.py (no optimizer or loop states). It is written to a temporary file that must load back
with load_autoencoder to the converted SAVi (the same reconstructions) before it replaces OUTPUT_CKPT, so a failed
conversion leaves an existing OUTPUT_CKPT as it was.
"""

import argparse
import functools
import json
import lightning
import os
from sold.modeling.autoencoder.savi import Corrector
from sold.modeling.autoencoder.savi.autoencoder import SAVi
from sold.modeling.autoencoder.savi.decoder import SaviCnnDecoder
from sold.modeling.autoencoder.savi.encoder import SaviCnnEncoder
from sold.modeling.autoencoder.savi.initializer import Learned
from sold.modeling.autoencoder.savi.predictor import ActionConditionalTransformerPredictor, TransformerPredictor
from sold.train_autoencoder import AutoencoderModule, load_autoencoder
import sys
import tempfile
import torch
from typing import Any

PREFIX = "savi."  # SOLD_SAVi's attribute holding SOLD's SAVi.
MODEL = "SOLD_SAVi"
SOLD_KEYS = {"channels", "feature_dim", "num_heads", "predictor_mlp_size"}  # The sold_dict settings build_savi reads.
ACTION_EMBEDDING = "predictor.action_embedding.weight"  # (slot_dim, action_dim), in action-conditional predictors.


def savi_weights(source: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The SAVi's weights in a SlotFormer checkpoint (or bare state_dict), without the prefix."""
    state_dict = source.get("state_dict", source)
    if not isinstance(state_dict, dict) or not any(key.startswith(PREFIX) for key in state_dict):
        raise ValueError(f"Expected a SlotFormer checkpoint with a state_dict of {PREFIX!r} weights.")
    if others := sorted(key for key in state_dict if not key.startswith(PREFIX)):
        raise ValueError(f"Expected only {PREFIX!r} weights, also got {others[:5]}.")
    return {key.removeprefix(PREFIX): value for key, value in state_dict.items()}


def check_params(params: dict[str, Any]) -> None:
    """Refuses parameters that are not SOLD_SAVi's or that describe layers other than the ones build_savi builds."""
    if params.get("model") != MODEL:
        raise ValueError(f"Expected parameters of a {MODEL} model, got {params.get('model')!r}.")
    slots, sold, encoder, decoder = (params[key] for key in ("slot_dict", "sold_dict", "enc_dict", "dec_dict"))
    if unknown := sorted(set(sold) - SOLD_KEYS):
        raise ValueError(f"Unknown sold_dict settings {unknown}: SOLD_SAVi options this converter does not rebuild.")
    channels = list(sold["channels"])
    expected = {
        "enc_dict.enc_channels": (encoder.get("enc_channels"), [3, *channels]),
        "enc_dict.enc_out_channels": (encoder.get("enc_out_channels"), sold["feature_dim"]),
        "dec_dict.dec_channels": (decoder.get("dec_channels"), [slots["slot_size"], *channels]),
    }
    if mismatches := [
        f"{key}={got} (expected {want})" for key, (got, want) in expected.items() if got not in (None, want)
    ]:
        raise ValueError(f"params.json disagrees with its sold_dict and slot_dict: {', '.join(mismatches)}.")


def build_savi(
    params: dict[str, Any], action_dim: int, action_conditional: bool = False, initial_iterations: int | None = None
) -> SAVi:
    """SOLD's SAVi with the architecture of SlotFormer's params (see the module docstring)."""
    check_params(params)
    slots, sold, encoder, decoder = (params[key] for key in ("slot_dict", "sold_dict", "enc_dict", "dec_dict"))
    image_size = tuple(params["resolution"])
    channels = list(sold["channels"])
    layers = len(channels)
    predictor_class = ActionConditionalTransformerPredictor if action_conditional else TransformerPredictor
    iterations = slots["num_iterations"]
    return SAVi(
        corrector=Corrector(
            slots["num_slots"],
            slots["slot_size"],
            feature_dim=sold["feature_dim"],
            num_iterations=iterations,
            num_initial_iterations=iterations if initial_iterations is None else initial_iterations,
            hidden_dim=slots["slot_mlp_size"],
        ),
        predictor=predictor_class(slots["slot_size"], action_dim, sold["num_heads"], sold["predictor_mlp_size"]),
        encoder=SaviCnnEncoder(image_size, channels, [encoder["enc_ks"]] * layers, [1] * layers, sold["feature_dim"]),
        decoder=SaviCnnDecoder(image_size, channels, [decoder["dec_ks"]] * layers, [1] * layers, slots["slot_size"]),
        initializer=Learned(slots["num_slots"], slots["slot_size"]),
    )


def convert(
    model_path: str,
    output_path: str,
    params_path: str | None = None,
    action_dim: int | None = None,
    initial_iterations: int | None = None,
    force: bool = False,
) -> SAVi:
    """Writes the AutoencoderModule checkpoint and returns the converted SAVi (checked as the module docstring says)."""
    params_path = params_path or os.path.join(os.path.dirname(os.path.abspath(model_path)), "params.json")
    if os.path.exists(output_path) and not force:
        raise FileExistsError(f"{output_path} exists; pass --force to overwrite it.")
    with open(params_path) as file:
        params = json.load(file)
    source = torch.load(model_path, map_location="cpu", weights_only=True)  # Tensors and plain data only.
    weights = savi_weights(source)
    action_conditional = ACTION_EMBEDDING in weights
    if action_conditional:
        trained_dim = weights[ACTION_EMBEDDING].shape[1]
        if action_dim not in (None, trained_dim):
            raise ValueError(f"The predictor was trained with {trained_dim}-dimensional actions, not {action_dim}.")
        action_dim = trained_dim
    action_dim = 2 if action_dim is None else action_dim
    savi = build_savi(params, action_dim, action_conditional, initial_iterations)
    savi.load_state_dict(weights, strict=True)  # Fails on any architecture mismatch, naming the keys.
    savi.eval()

    module = AutoencoderModule(savi, optimizer=functools.partial(torch.optim.Adam, lr=params["lr"]))
    checkpoint = {
        "pytorch-lightning_version": lightning.__version__,
        "epoch": source.get("epoch"),
        "global_step": source.get("it"),
        "state_dict": module.state_dict(),
        "hparams_name": "kwargs",
        "hyper_parameters": dict(module.hparams),
        "slotformer": {"source": os.path.abspath(model_path), "params": params},
    }
    directory = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(directory, exist_ok=True)
    handle, temporary = tempfile.mkstemp(suffix=".ckpt", dir=directory)  # The same file system: os.replace is atomic.
    os.close(handle)
    try:
        torch.save(checkpoint, temporary)
        loaded = load_autoencoder(temporary).eval()
        generator = torch.Generator().manual_seed(0)
        images = torch.rand(1, 3, 3, *savi.decoder.image_size, generator=generator)
        actions = torch.rand(1, 3, action_dim, generator=generator) * 2 - 1
        with torch.no_grad():
            expected, actual = savi(images, actions)["reconstructions"], loaded(images, actions)["reconstructions"]
        if not torch.equal(expected, actual):
            raise RuntimeError(f"The checkpoint for {output_path} does not load back to the converted SAVi.")
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(temporary, 0o666 & ~umask)  # A new file's permissions, not mkstemp's private ones.
        os.replace(temporary, output_path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return savi


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="SlotFormer's checkpoint (.pth)")
    parser.add_argument("output", help="the AutoencoderModule checkpoint to write (.ckpt)")
    parser.add_argument("--params", help="SlotFormer's params.json (default: next to the model)")
    parser.add_argument("--action-dim", type=int, help="the environment's action size (default: the predictor's, or 2)")
    parser.add_argument(
        "--initial-iterations",
        type=int,
        help="corrector iterations on the first frame (default: params' num_iterations, as SlotFormer trained it)",
    )
    parser.add_argument("--force", action="store_true", help="overwrite an existing output")
    args = parser.parse_args(argv)
    savi = convert(args.model, args.output, args.params, args.action_dim, args.initial_iterations, args.force)
    corrector = savi.corrector
    print(
        f"Wrote {args.output}: {savi.num_slots} slots of {savi.slot_dim}, {tuple(savi.decoder.image_size)} frames, "
        f"{corrector.num_initial_iterations} + {corrector.num_iterations} iterations, "
        f"{type(savi.predictor).__name__}; it loads back to the converted SAVi."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
