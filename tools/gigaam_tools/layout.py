"""Conversion of reference GigaAM models into the gigaam-swift model directory format."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import torch
from omegaconf import OmegaConf
from safetensors.numpy import load_file, save_file
from torch import nn

# Version 2 requires the feature window and mel filters in the weights; the library refuses other versions.
FORMAT_VERSION: Final = 2
FEATURE_PREFIX: Final = "preprocessor."
WEIGHT_PREFIXES: Final = (FEATURE_PREFIX, "encoder.", "head.", "heads.", "language_embedding.", "language_fusion.")
STYLE_BY_HEAD: Final = {"e2e": "formatted", "raw": "raw"}
SHARED_ROTARY_PREFIX: Final = "encoder.encoder.rope_bank.tables."
STACK_ROTARY: Final = re.compile(r"encoder\.encoder\.encoders\.\d+\.rope_bank\.tables\.(?P<table>.+)")
MANIFEST_NAME: Final = "gigaam.json"
WEIGHTS_NAME: Final = "model.safetensors"


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """A head's pieces and, for SentencePiece, the text its tokenizer writes for the unknown piece."""

    tokenizer: str
    pieces: list[str]
    unknown_surface: str | None = None

    @classmethod
    def from_decoding(cls, decoding) -> "Vocabulary":
        tokenizer = decoding.tokenizer
        if tokenizer.charwise:
            return cls(tokenizer="characters", pieces=list(tokenizer.vocab))

        model = tokenizer.model
        pieces = [model.IdToPiece(index) for index in range(len(model))]

        return cls(tokenizer="sentencepiece", pieces=pieces, unknown_surface=model.DecodeIds([model.unk_id()]))


class ConvertedModel:
    """A reference model's weights in MLX layout and the manifest that describes them."""

    def __init__(self, weights: dict[str, np.ndarray], manifest: dict) -> None:
        self.weights = weights
        self.manifest = manifest

    @classmethod
    def from_asr(
        cls, model, identifier: str, single_head_style: str, dtype: np.dtype | Mapping[str, np.dtype]
    ) -> "ConvertedModel":
        cfg = model.cfg
        manifest = {
            "format_version": FORMAT_VERSION,
            "identifier": identifier,
            "preprocessor": _section(cfg.preprocessor),
            "encoder": _section(cfg.encoder),
            "heads": cls._heads(model, single_head_style),
        }

        streaming = cfg.get("streaming")
        if streaming is not None:
            manifest["streaming"] = OmegaConf.to_container(streaming, resolve=True)

        if getattr(model, "language_embedding", None) is not None:
            manifest["language_conditioning"] = OmegaConf.to_container(cfg.language_conditioning, resolve=True)

        return cls(_mlx_weights(model, dtype), manifest)

    @classmethod
    def from_vad(cls, model, dtype: np.dtype | Mapping[str, np.dtype]) -> "ConvertedModel":
        cfg = model.cfg
        manifest = {
            "format_version": FORMAT_VERSION,
            "identifier": "vad",
            "preprocessor": _section(cfg.preprocessor),
            "encoder": _section(cfg.encoder),
            "head": {"feat_in": cfg.head.feat_in, "num_classes": cfg.head.num_classes},
            "window_seconds": cfg.vad.window_sec,
        }

        return cls(_mlx_weights(model, dtype), manifest)

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        save_file(self.weights, str(directory / WEIGHTS_NAME))
        text = json.dumps(self.manifest, ensure_ascii=False, indent=2)
        (directory / MANIFEST_NAME).write_text(text + "\n", encoding="utf-8")

    @staticmethod
    def _heads(model, single_head_style: str) -> list[dict]:
        if hasattr(model, "heads"):
            heads = [
                (STYLE_BY_HEAD[name], f"heads.{name}.", model.cfg.heads[name], model.decodings[name])
                for name in model.heads
            ]
        else:
            heads = [(single_head_style, "head.", model.cfg.head, model.decoding)]

        entries = []

        for style, prefix, head_cfg, decoding in heads:
            vocabulary = Vocabulary.from_decoding(decoding)
            entry = {
                "style": style,
                "weights_prefix": prefix,
                "tokenizer": vocabulary.tokenizer,
                "vocabulary": vocabulary.pieces,
                "blank_id": decoding.blank_id,
            }

            if vocabulary.unknown_surface is not None:
                entry["unknown_surface"] = vocabulary.unknown_surface

            if str(head_cfg["_target_"]).endswith("RNNTHead"):
                entry["decoder"] = "rnnt"
                entry["max_symbols_per_step"] = decoding.max_symbols
                entry["prediction"] = OmegaConf.to_container(head_cfg["decoder"], resolve=True)
                entry["joint"] = OmegaConf.to_container(head_cfg["joint"], resolve=True)
            else:
                entry["decoder"] = "ctc"
                entry["feat_in"] = head_cfg["feat_in"]
                entry["num_classes"] = head_cfg["num_classes"]

            entries.append(entry)

        return entries


def _section(cfg) -> dict:
    """A reference hydra section without `_target_`, with the reference class name as `type`."""
    values = OmegaConf.to_container(cfg, resolve=True)
    target = values.pop("_target_")

    return {"type": target.rsplit(".", 1)[-1], **values}


def _mlx_weights(model: nn.Module, dtype: np.dtype | Mapping[str, np.dtype]) -> dict[str, np.ndarray]:
    """Every tensor of the model's state, kernels channels last, in `dtype` or in the dtype it maps each name to.

    With one `dtype`, the feature window and mel filters stay float32: the v4 and VAD checkpoints store them exactly,
    and features of quiet bands depend on every bit of them.
    """
    convolutions = {name for name, module in model.named_modules() if isinstance(module, nn.Conv1d | nn.Conv2d)}
    weights = {}

    for name, tensor in model.state_dict().items():
        if not name.startswith(WEIGHT_PREFIXES):
            raise ValueError(f"the model state has {name}, which the library cannot run")

        module, _, parameter = name.rpartition(".")
        array = tensor.detach().to(torch.float32).cpu().numpy()

        if module in convolutions and parameter == "weight":
            array = np.moveaxis(array, 1, -1)

        if isinstance(dtype, Mapping):
            target = dtype[name]
        elif name.startswith(FEATURE_PREFIX):
            target = np.float32
        else:
            target = dtype

        weights[name] = array.astype(target, order="C")

    require_shared_rotary_copies(weights)

    return weights


def require_shared_rotary_copies(weights: Mapping[str, np.ndarray]) -> None:
    """Fails unless each Zapformer stack's copy of a rotary table equals the shared table bit for bit.

    The library reads only the shared tables and skips the copies, so a differing copy would be ignored silently.
    """

    for name, array in weights.items():
        match = STACK_ROTARY.fullmatch(name)
        if match is None:
            continue

        shared = weights.get(SHARED_ROTARY_PREFIX + match["table"])
        if shared is None or shared.dtype != array.dtype or not np.array_equal(shared, array):
            raise ValueError(f"{name} differs from the shared rotary table, which the library reads instead")


def load_mlx_weights(model: nn.Module, path: Path) -> None:
    """Loads weights in the library's layout into a reference model of the same architecture."""
    convolutions = {name for name, module in model.named_modules() if isinstance(module, nn.Conv1d | nn.Conv2d)}
    state = {}

    for name, array in load_file(str(path)).items():
        module, _, parameter = name.rpartition(".")
        if module in convolutions and parameter == "weight":
            array = np.moveaxis(array, -1, 1)

        state[name] = torch.from_numpy(np.ascontiguousarray(array))

    missing, unexpected = model.load_state_dict(state, strict=False)

    missing = [name for name in missing if name.startswith(WEIGHT_PREFIXES)]
    if missing or unexpected:
        raise ValueError(f"{path} does not fit the model: missing {missing}, unexpected {unexpected}")
