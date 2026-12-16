import json

import pytest

from gigaam_tools.configurations import (
    COUNTERPARTS,
    SNAPSHOT,
    checkpoints,
    reduced,
    tiny_configuration,
)

REFERENCE: dict = json.loads(SNAPSHOT.read_text())


def test_snapshot_covers_every_pinned_checkpoint():
    assert {name: entry["digests"] for name, entry in REFERENCE.items()} == {
        checkpoint.name: checkpoint.digests for checkpoint in checkpoints()
    }


@pytest.mark.parametrize("name", sorted(COUNTERPARTS))
def test_tiny_model_copies_every_non_size_key_of_its_counterpart(name):
    entry = REFERENCE[name]

    assert entry["counterpart"] == COUNTERPARTS[name]
    assert reduced(tiny_configuration(COUNTERPARTS[name])) == entry["configuration"]


def test_reduction_clears_size_keys_at_any_depth():
    configuration = {"model_name": "x", "encoder": {"d_model": 768, "flash_attn": False}, "film": {"every_n": 4}}

    assert reduced(configuration) == {"encoder": {"d_model": None, "flash_attn": False}, "film": {"every_n": None}}
