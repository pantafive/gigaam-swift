import hashlib
import importlib.metadata
import json
import re
import subprocess
from pathlib import Path
from typing import Final

import gigaam
import numpy as np
import pytest
import torch
from safetensors.numpy import load_file, save_file

from gigaam_tools.convert import (
    CATALOG,
    CATALOG_NAME,
    GIGAAM_REPOSITORY,
    GIGAAM_REVISION,
    MODEL_FILES,
    VAD,
    CatalogModel,
    Checkpoint,
    Converter,
    Provenance,
    files,
    replace,
    stored_dtypes,
    verify,
)
from gigaam_tools.layout import FEATURE_PREFIX, FORMAT_VERSION, MANIFEST_NAME, WEIGHTS_NAME, ConvertedModel
from gigaam_tools.tiny import TINY_MODELS

CONTENT = b"reference checkpoint"


@pytest.fixture(scope="module")
def checkpoint(calibration):
    """A tiny model whose state is stored as the real checkpoints store theirs: encoder in float16, the rest float32."""
    spec = TINY_MODELS[0]
    model = spec.build(seed=1, calibration=calibration)
    state = {}

    for name, tensor in model.state_dict().items():
        encoder = name.startswith("encoder.") and tensor.is_floating_point()
        state[name] = tensor.half() if encoder else tensor.clone()

    model.load_state_dict(state)

    return spec, model, state


def test_catalog_pins_every_reference_file():
    for checkpoint in [VAD, *(entry.checkpoint for entry in CATALOG)]:
        assert checkpoint.path in checkpoint.digests
        assert all(len(digest) == 64 for digest in checkpoint.digests.values())


def test_fetch_downloads_missing_files_and_verifies_them(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.ckpt").write_bytes(CONTENT)
    converter = Converter(tmp_path / "cache", tmp_path / "output", source.as_uri())

    converter.fetch(Checkpoint("model", {"model.ckpt": hashlib.sha256(CONTENT).hexdigest()}))

    assert (tmp_path / "cache" / "model.ckpt").read_bytes() == CONTENT
    assert not (tmp_path / "cache" / "model.ckpt.partial").exists()


def test_fetch_keeps_a_download_with_the_wrong_digest_out_of_the_cache(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.ckpt").write_bytes(b"tampered")
    cache = tmp_path / "cache"
    converter = Converter(cache, tmp_path / "output", source.as_uri())

    with pytest.raises(ValueError, match="not the pinned"):
        converter.fetch(Checkpoint("model", {"model.ckpt": hashlib.sha256(CONTENT).hexdigest()}))

    assert list(cache.iterdir()) == []


def test_fetch_refuses_a_file_whose_digest_differs(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "model.ckpt").write_bytes(b"tampered")
    converter = Converter(cache, tmp_path / "output", (tmp_path / "missing").as_uri())

    with pytest.raises(ValueError, match="not the pinned"):
        converter.fetch(Checkpoint("model", {"model.ckpt": hashlib.sha256(CONTENT).hexdigest()}))


def test_conversion_keeps_the_dtype_and_bits_of_every_checkpoint_tensor(checkpoint, tmp_path):
    spec, model, state = checkpoint
    converted = ConvertedModel.from_asr(model, spec.identifier, spec.single_head_style, stored_dtypes(state))
    converted.write(tmp_path)

    verify(tmp_path / WEIGHTS_NAME, model, state)
    written = load_file(str(tmp_path / WEIGHTS_NAME))
    assert {written[name].dtype for name in written if name.startswith("encoder.")} == {np.dtype(np.float16)}
    assert {written[name].dtype for name in written if name.startswith(FEATURE_PREFIX)} == {np.dtype(np.float32)}


def test_verification_fails_on_a_changed_tensor(checkpoint, tmp_path):
    spec, model, state = checkpoint
    ConvertedModel.from_asr(model, spec.identifier, spec.single_head_style, stored_dtypes(state)).write(tmp_path)
    written = load_file(str(tmp_path / WEIGHTS_NAME))
    name = next(name for name in written if name.startswith("encoder."))
    written[name] = written[name].copy()
    written[name].flat[0] = np.nextafter(written[name].flat[0], np.float16(1))
    save_file(written, str(tmp_path / WEIGHTS_NAME))

    with pytest.raises(ValueError, match=re.escape(name)):
        verify(tmp_path / WEIGHTS_NAME, model, state)


def test_verification_fails_on_a_widened_tensor(checkpoint, tmp_path):
    spec, model, state = checkpoint
    ConvertedModel.from_asr(model, spec.identifier, spec.single_head_style, np.float32).write(tmp_path)

    with pytest.raises(ValueError, match=r"changed encoder\."):
        verify(tmp_path / WEIGHTS_NAME, model, state)


def test_files_lists_size_and_digest_by_relative_path(tmp_path):
    (tmp_path / "vad").mkdir()
    (tmp_path / "vad" / "model.safetensors").write_bytes(CONTENT)

    assert files(tmp_path) == {
        "vad/model.safetensors": {"size": len(CONTENT), "sha256": hashlib.sha256(CONTENT).hexdigest()}
    }


def test_stored_dtypes_are_the_checkpoint_dtypes():
    state = {"half": torch.zeros(1, dtype=torch.float16), "single": torch.zeros(1)}

    assert stored_dtypes(state) == {"half": np.dtype(np.float16), "single": np.dtype(np.float32)}


def test_source_record_names_every_file_the_conversion_read():
    entry = CATALOG[-1]
    record = Provenance.record("https://example.test/GigaAM", [entry.checkpoint, VAD])
    pinned = entry.checkpoint.digests | VAD.digests

    assert record["files"] == {
        name: {"url": f"https://example.test/GigaAM/{name}", "sha256": digest} for name, digest in pinned.items()
    }
    assert record["reference"] == {"repository": GIGAAM_REPOSITORY, "revision": GIGAAM_REVISION}
    assert re.fullmatch("[0-9a-f]{40}", record["converter"]["revision"])


class LocalGigaam:
    """An installed gigaam distribution whose PEP 610 record is `record`."""

    def __init__(self, record):
        self.record = record

    def read_text(self, name):
        return json.dumps(self.record) if name == "direct_url.json" and self.record is not None else None


@pytest.mark.parametrize(
    "record",
    [
        {"url": "file:///Users/someone/GigaAM", "dir_info": {}},
        {"url": GIGAAM_REPOSITORY, "vcs_info": {"vcs": "git", "commit_id": "0" * 40}},
        None,
    ],
    ids=["local path", "other commit", "no record"],
)
def test_source_record_refuses_an_unpinned_gigaam(monkeypatch, record):
    original = importlib.metadata.distribution

    def distribution(name):
        return LocalGigaam(record) if name == "gigaam" else original(name)

    monkeypatch.setattr(importlib.metadata, "distribution", distribution)

    with pytest.raises(RuntimeError, match=re.escape(f"not {GIGAAM_REPOSITORY} at")):
        Provenance.reference()


def git(directory, *arguments):
    subprocess.run(["git", "-C", str(directory), *arguments], check=True, capture_output=True)


def test_untracked_converter_files_count_as_modified(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "convert.py").write_text("converter")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "-c", "user.name=test", "-c", "user.email=test@example.test", "commit", "-q", "-m", "converter")
    (tmp_path / "README.md").write_text("outside the converter")

    assert Provenance.converter(tools)["modified"] is False

    (tools / "helper.py").write_text("untracked")

    assert Provenance.converter(tools)["modified"] is True


def test_the_converter_record_needs_a_git_checkout(tmp_path):
    with pytest.raises(RuntimeError, match="must run from a git checkout"):
        Provenance.converter(tmp_path)


DEMO: Final = Checkpoint("demo", {"demo.ckpt": hashlib.sha256(CONTENT).hexdigest()})


def test_a_file_named_like_the_model_in_the_working_directory_stops_the_load(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / DEMO.name).write_bytes(b"not a pinned checkpoint")

    with pytest.raises(FileExistsError, match="unpickled unchecked"):
        Converter(tmp_path / "cache", tmp_path).load(DEMO)


@pytest.mark.parametrize("extra", [None, "demo_tokenizer.model"])
def test_the_model_loads_from_its_pinned_files_alone(tmp_path, monkeypatch, extra):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "demo.ckpt").write_bytes(CONTENT)
    (cache / "stray.ckpt").write_bytes(b"a file the pins do not list")
    seen = []

    def load_model(name, fp16_encoder, device, download_root):
        root = Path(download_root)
        seen.extend(sorted(path.name for path in root.iterdir()))

        if extra:
            (root / extra).write_bytes(b"downloaded by gigaam")

        return name

    monkeypatch.setattr(gigaam, "load_model", load_model)
    converter = Converter(cache, tmp_path)

    if extra:
        with pytest.raises(ValueError, match=re.escape(f"unpinned files ['{extra}']")):
            converter.load(DEMO)
    else:
        assert converter.load(DEMO) == "demo"

    assert seen == ["demo.ckpt"]
    assert sorted(path.name for path in cache.iterdir()) == ["demo.ckpt", "stray.ckpt"]


class StubConverter(Converter):
    """Writes the files of a model directory without converting checkpoints, then optionally a stray file or fails."""

    def __init__(self, output, stray=None, failure=None):
        super().__init__(output / "cache", output)
        self.stray = stray
        self.failure = failure

    def write(self, entry: CatalogModel, directory):
        for name in MODEL_FILES:
            (directory / name).parent.mkdir(parents=True, exist_ok=True)
            (directory / name).write_text(f"new {name}")

        if self.stray and self.stray.endswith("/"):
            (directory / self.stray).mkdir()
        elif self.stray:
            (directory / self.stray).write_text("stray")

        if self.failure:
            raise self.failure


@pytest.fixture
def previous(tmp_path):
    """A model directory left by an earlier conversion."""
    directory = tmp_path / CATALOG[0].identifier
    directory.mkdir()
    (directory / WEIGHTS_NAME).write_text("old")

    return directory


def test_conversion_replaces_the_previous_directory(tmp_path, previous):
    written = StubConverter(tmp_path).convert(CATALOG[0])

    assert written.keys() == MODEL_FILES
    assert files(previous) == written
    assert sorted(path.name for path in tmp_path.iterdir()) == [previous.name]


@pytest.mark.parametrize(
    ("stray", "failure", "message"),
    [
        (None, ValueError("changed encoder.w"), "changed encoder"),
        (".DS_Store", None, r"\.DS_Store"),
        ("empty/", None, "'empty'"),
    ],
)
def test_a_failed_conversion_keeps_the_previous_directory(tmp_path, previous, stray, failure, message):
    with pytest.raises(ValueError, match=message):
        StubConverter(tmp_path, stray, failure).convert(CATALOG[0])

    assert (previous / WEIGHTS_NAME).read_text() == "old"
    assert sorted(path.name for path in tmp_path.iterdir()) == [previous.name]


def test_a_failed_rename_restores_the_previous_directory(tmp_path, previous):
    with pytest.raises(OSError):
        replace(tmp_path / "absent", previous)

    assert (previous / WEIGHTS_NAME).read_text() == "old"
    assert sorted(path.name for path in tmp_path.iterdir()) == [previous.name]


def test_an_interrupted_rename_restores_the_previous_directory(tmp_path, previous, monkeypatch):
    staging = tmp_path / "staging"
    staging.mkdir()
    rename = Path.rename

    def interrupted(path, target):
        if path == staging:
            raise KeyboardInterrupt

        return rename(path, target)

    monkeypatch.setattr(Path, "rename", interrupted)

    with pytest.raises(KeyboardInterrupt):
        replace(staging, previous)

    assert (previous / WEIGHTS_NAME).read_text() == "old"


def test_a_symlinked_model_directory_is_refused(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / WEIGHTS_NAME).write_text("old")
    output = tmp_path / "output"
    output.mkdir()
    link = output / CATALOG[0].identifier
    link.symlink_to(target)

    with pytest.raises(ValueError, match="symbolic link"):
        StubConverter(output).convert(CATALOG[0])

    assert link.resolve() == target
    assert (target / WEIGHTS_NAME).read_text() == "old"
    assert sorted(path.name for path in output.iterdir()) == [link.name]


def test_recovery_restores_a_lone_previous_directory_and_removes_temporaries(tmp_path):
    lone, replaced, partial = (entry.identifier for entry in CATALOG[:3])

    for name in (f".{lone}.previous", replaced, f".{replaced}.previous", f".{partial}.partial"):
        (tmp_path / name).mkdir()
        (tmp_path / name / WEIGHTS_NAME).write_text(name)

    (tmp_path / f".{CATALOG_NAME}.partial").write_text("{}")
    Converter(tmp_path / "cache", tmp_path).recover()

    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([lone, replaced])
    assert (tmp_path / lone / WEIGHTS_NAME).read_text() == f".{lone}.previous"
    assert (tmp_path / replaced / WEIGHTS_NAME).read_text() == replaced


def model_directory(directory, version=FORMAT_VERSION, vad_version=FORMAT_VERSION):
    """A model directory with every file, its manifests in the given format versions."""

    for name in MODEL_FILES:
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(name)

    (directory / MANIFEST_NAME).write_text(json.dumps({"format_version": version}))
    (directory / "vad" / MANIFEST_NAME).write_text(json.dumps({"format_version": vad_version}))


def test_the_catalog_lists_every_converted_directory_from_disk(tmp_path):
    first, second = (tmp_path / entry.identifier for entry in CATALOG[:2])
    model_directory(first)
    model_directory(second)
    (second / WEIGHTS_NAME).write_text("changed after an earlier catalog")

    catalog = Converter(tmp_path / "cache", tmp_path).catalog()

    assert catalog == {
        first.name: {"format_version": FORMAT_VERSION, "files": files(first)},
        second.name: {"format_version": FORMAT_VERSION, "files": files(second)},
    }


@pytest.mark.parametrize(
    ("version", "vad_version", "missing"),
    [(1, FORMAT_VERSION, None), (FORMAT_VERSION, 1, None), (FORMAT_VERSION, FORMAT_VERSION, f"vad/{MANIFEST_NAME}")],
)
def test_the_catalog_refuses_a_directory_in_another_format(tmp_path, version, vad_version, missing):
    directory = tmp_path / CATALOG[0].identifier
    model_directory(directory, version, vad_version)

    if missing:
        (directory / missing).unlink()

    with pytest.raises(ValueError, match="convert it again"):
        Converter(tmp_path / "cache", tmp_path).catalog()
