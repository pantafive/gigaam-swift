"""The configurations of the reference checkpoints, reduced to the keys a tiny model must copy.

A tiny model scales its counterpart down, so keys that size layers differ, and every other key must match: a
setting the tiny models leave out is a setting the Swift tests never exercise. `gigaam-fixtures configurations`
snapshots the reduced configurations, and the tool tests compare them with the tiny ones without the checkpoints.
"""

import collections
import json
import typing
from pathlib import Path
from typing import Final

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode

from .convert import CATALOG, DEFAULT_CACHE, VAD, Checkpoint, Converter
from .tiny import TINY_MODELS
from .tiny import VAD as TINY_VAD

SNAPSHOT: Final = Path(__file__).resolve().parents[1] / "tests" / "reference_configurations.json"
TINY_VAD_IDENTIFIER: Final = "tiny-vad"

# Keys that size layers. `every_n` places FiLM by layer count, which the tiny encoders scale down with the rest.
SIZE_KEYS: Final = frozenset(
    {
        "feat_in",
        "n_layers",
        "d_model",
        "n_heads",
        "ff_expansion_factor",
        "frontend_channels",
        "encoder_dim",
        "num_encoder_layers",
        "query_head_dim",
        "value_head_dim",
        "num_heads",
        "feedforward_multiple",
        "num_classes",
        "pred_hidden",
        "pred_rnn_layers",
        "enc_hidden",
        "joint_hidden",
        "num_slots",
        "embedding_dim",
        "hidden",
        "every_n",
    }
)
# Keys of the vocabulary and language data, which the tiny models pick for the seed search rather than copy.
DATA_KEYS: Final = frozenset({"vocabulary", "model_path", "languages"})
# Top-level keys the reference stores for its loader and never reads to build or run a model.
UNREAD_KEYS: Final = frozenset({"model_name", "hashes", "model_class", "sample_rate"})
# The pickled configurations hold omegaconf containers, which a weights-only load rejects unless allowed.
CONFIGURATION_GLOBALS: Final = (
    DictConfig,
    ListConfig,
    ContainerMetadata,
    Metadata,
    AnyNode,
    typing.Any,
    dict,
    list,
    int,
    collections.defaultdict,
)

COUNTERPARTS: Final = {
    "v3_ctc": "tiny-conformer-ctc",
    "v3_e2e_ctc": "tiny-conformer-ctc",
    "v3_rnnt": "tiny-conformer-rnnt",
    "v3_e2e_rnnt": "tiny-conformer-rnnt",
    "v4_ctc": "tiny-zapformer-ctc",
    "v4_rnnt": "tiny-zapformer-rnnt",
    "multilingual_v2_rnnt": "tiny-multilingual-rnnt",
    VAD.name: TINY_VAD_IDENTIFIER,
}


def reduced(configuration: dict) -> dict:
    """The configuration without its unread and data keys, with every size key kept but its value cleared."""
    return {key: _cleared(key, value) for key, value in configuration.items() if key not in UNREAD_KEYS}


def _cleared(key: str, value):
    if key in SIZE_KEYS:
        return None

    if isinstance(value, dict):
        return {inner: _cleared(inner, item) for inner, item in value.items() if inner not in DATA_KEYS}

    return value


def tiny_configuration(identifier: str) -> dict:
    """The configuration of a tiny model, as plain JSON values."""

    if identifier == TINY_VAD_IDENTIFIER:
        return json.loads(json.dumps(TINY_VAD))

    model = next(spec for spec in TINY_MODELS if spec.identifier == identifier)

    return json.loads(json.dumps(model.configuration()))


def checkpoints() -> list[Checkpoint]:
    """Every reference checkpoint with a tiny counterpart."""
    return [entry.checkpoint for entry in CATALOG] + [VAD]


class ReferenceConfigurations:
    """Reads the configurations of the reference checkpoints from the shared cache."""

    def __init__(self, cache: Path = DEFAULT_CACHE) -> None:
        self.converter = Converter(cache, cache)

    def read(self, checkpoint: Checkpoint) -> dict:
        """The configuration of a checkpoint whose files match their pinned digests."""
        self.converter.fetch(checkpoint)
        path = self.converter.cache / checkpoint.path

        with torch.serialization.safe_globals(list(CONFIGURATION_GLOBALS)):
            stored = torch.load(path, map_location="cpu", weights_only=True, mmap=True)

        return OmegaConf.to_container(stored["cfg"], resolve=True)

    def snapshot(self) -> dict[str, dict]:
        """The reduced configuration of every checkpoint, keyed by name, with the digests it was read under."""
        return {
            checkpoint.name: {
                "digests": checkpoint.digests,
                "counterpart": COUNTERPARTS[checkpoint.name],
                "configuration": reduced(self.read(checkpoint)),
            }
            for checkpoint in checkpoints()
        }

    def write(self, path: Path = SNAPSHOT) -> None:
        path.write_text(json.dumps(self.snapshot(), indent=2, ensure_ascii=False) + "\n")
