import json
from typing import Final

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file
from sentencepiece import SentencePieceProcessor
from torch import nn

from gigaam_tools.layout import (
    FEATURE_PREFIX,
    MANIFEST_NAME,
    WEIGHT_PREFIXES,
    WEIGHTS_NAME,
    ConvertedModel,
    load_mlx_weights,
    require_shared_rotary_copies,
)
from gigaam_tools.tiny import CHARACTERS, TINY_MODELS, TOKENIZERS, VOCABULARY_BY_STYLE, tiny_vad

# What `SentencePieceProcessor.decode` writes for the unknown piece of each tokenizer.
UNKNOWN_SURFACES: Final = {
    "v3_e2e_ctc_tokenizer.model": " ⁇ ",
    "v4_rnnt_e2e_tokenizer.model": " ⁇ ",
    "v4_rnnt_raw_tokenizer.model": " ",
}


@pytest.fixture(scope="module", params=TINY_MODELS, ids=[spec.identifier for spec in TINY_MODELS])
def conversion(request, calibration):
    spec = request.param
    model = spec.build(seed=1, calibration=calibration)

    return spec, model, ConvertedModel.from_asr(model, spec.identifier, spec.single_head_style, np.float32)


def test_weights_are_the_encoder_and_heads_with_channels_last_kernels(conversion):
    _, model, converted = conversion
    kernels = {f"{name}.weight" for name, module in model.named_modules() if isinstance(module, nn.Conv1d | nn.Conv2d)}
    state = model.state_dict()
    reference = {name: tensor.numpy() for name, tensor in state.items() if name.startswith(WEIGHT_PREFIXES)}

    assert converted.weights.keys() == reference.keys()
    assert kernels & reference.keys()

    for name, array in reference.items():
        expected = np.moveaxis(array, 1, -1) if name in kernels else array
        np.testing.assert_array_equal(converted.weights[name], expected, err_msg=name)
        assert converted.weights[name].flags.c_contiguous


def test_manifest_describes_every_head(conversion):
    spec, _, converted = conversion
    heads = converted.manifest["heads"]
    styles = ["formatted", "raw"] if spec.encoder == "zapformer" else [spec.single_head_style]

    assert sorted(head["style"] for head in heads) == styles

    for head in heads:
        tokenizer = spec.tokenizers[head["style"]]
        vocabulary = VOCABULARY_BY_STYLE[head["style"]] if tokenizer == CHARACTERS else _pieces(tokenizer)
        assert head["decoder"] == spec.decoder
        assert head["tokenizer"] == ("characters" if tokenizer == CHARACTERS else "sentencepiece")
        assert head["vocabulary"] == vocabulary
        assert head["blank_id"] == len(vocabulary)
        assert any(name.startswith(head["weights_prefix"]) for name in converted.weights)


def test_manifest_keeps_the_text_of_the_unknown_piece(conversion):
    spec, _, converted = conversion
    surfaces = {head["style"]: head.get("unknown_surface") for head in converted.manifest["heads"]}

    assert surfaces == {style: UNKNOWN_SURFACES.get(tokenizer) for style, tokenizer in spec.tokenizers.items()}


def test_manifest_keeps_streaming_contexts_of_streaming_models(conversion):
    spec, _, converted = conversion
    contexts = converted.manifest.get("streaming", {}).get("contexts", [])
    expected = [160, 320, 640] if spec.encoder == "zapformer" else []

    assert [context["future_context_ms"] for context in contexts] == expected


def test_write_round_trips(conversion, tmp_path):
    _, _, converted = conversion
    converted.write(tmp_path)

    assert json.loads((tmp_path / MANIFEST_NAME).read_text(encoding="utf-8")) == converted.manifest
    weights = load_file(str(tmp_path / WEIGHTS_NAME))
    assert weights.keys() == converted.weights.keys()

    for name, array in converted.weights.items():
        np.testing.assert_array_equal(weights[name], array, err_msg=name)


def test_weights_load_back_into_the_reference(conversion, calibration, tmp_path):
    spec, model, converted = conversion
    converted.write(tmp_path)
    other = spec.build(seed=2, calibration=calibration)
    load_mlx_weights(other, tmp_path / WEIGHTS_NAME)

    loaded = other.state_dict()

    for name, tensor in model.state_dict().items():
        if name.startswith(WEIGHT_PREFIXES):
            assert torch.equal(loaded[name], tensor), name


def test_half_precision_conversion_keeps_the_feature_buffers_exact(calibration):
    spec = TINY_MODELS[-1]
    model = spec.build(seed=1, calibration=calibration)
    converted = ConvertedModel.from_asr(model, spec.identifier, spec.single_head_style, np.float16)
    state = model.state_dict()

    buffers = {name for name in converted.weights if name.startswith(FEATURE_PREFIX)}
    assert len(buffers) == 2

    for name, array in converted.weights.items():
        if name in buffers:
            np.testing.assert_array_equal(array, state[name].numpy(), err_msg=name)
        else:
            assert array.dtype == np.float16, name


def test_conversion_rejects_state_it_does_not_export(calibration):
    spec = TINY_MODELS[0]
    model = spec.build(seed=1, calibration=calibration)
    model.register_buffer("unknown", torch.zeros(1))

    with pytest.raises(ValueError, match="unknown"):
        ConvertedModel.from_asr(model, spec.identifier, spec.single_head_style, np.float32)


def test_vad_manifest():
    converted = ConvertedModel.from_vad(tiny_vad(seed=1), np.float32)

    assert converted.manifest["identifier"] == "vad"
    assert converted.manifest["encoder"]["type"] == "ConformerEncoder"
    assert converted.manifest["head"] == {"feat_in": 16, "num_classes": 1}
    assert converted.manifest["window_seconds"] == 10.0
    assert all(name.startswith(WEIGHT_PREFIXES) for name in converted.weights)


def _pieces(tokenizer: str) -> list[str]:
    model = SentencePieceProcessor(model_file=str(TOKENIZERS / tokenizer))
    return [model.IdToPiece(index) for index in range(model.vocab_size())]


def test_rotary_copies_must_equal_the_shared_tables():
    table = np.arange(4, dtype=np.float32)
    weights = {
        "encoder.encoder.rope_bank.tables.t.cos": table,
        "encoder.encoder.encoders.0.rope_bank.tables.t.cos": table.copy(),
    }
    require_shared_rotary_copies(weights)

    for copy in (table + 1, table.astype(np.float16)):
        weights["encoder.encoder.encoders.1.rope_bank.tables.t.cos"] = copy

        with pytest.raises(ValueError, match=r"encoders\.1\.rope_bank\.tables\.t\.cos differs"):
            require_shared_rotary_copies(weights)

    del weights["encoder.encoder.rope_bank.tables.t.cos"]
    weights["encoder.encoder.encoders.1.rope_bank.tables.t.cos"] = table

    with pytest.raises(ValueError, match="differs"):
        require_shared_rotary_copies(weights)
