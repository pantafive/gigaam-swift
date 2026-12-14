"""Conversion of the ai-sage GigaAM checkpoints into the library's model directories.

uv run gigaam-convert --output DIR             # every model of the catalog
uv run gigaam-convert v3-rnnt --output DIR     # one model

Each file the conversion reads is pinned by its SHA-256 and verified before anything unpickles it. Every tensor
keeps the dtype of the checkpoint, and the written weights are compared with the checkpoint bit for bit. Each model
directory gets the voice activity detector in `vad/`, the GigaAM license and `SOURCE.json`, which records where
its weights come from; `catalog.json` lists the format version and the size and SHA-256 of every file of every model
directory under the output, recomputed on each run, for the library's catalog.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import gigaam
import numpy as np
import torch
from safetensors.numpy import load_file
from torch import nn

from gigaam_tools.layout import FORMAT_VERSION, MANIFEST_NAME, WEIGHTS_NAME, ConvertedModel

REFERENCE_URL: Final = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM"
GIGAAM_REPOSITORY: Final = "https://github.com/salute-developers/GigaAM"
GIGAAM_REVISION: Final = "323ca6982c2238f9a7dd728e769dce09e1bcb908"
DEFAULT_CACHE: Final = Path("~/.cache/gigaam").expanduser()
LICENSE_NAME: Final = "LICENSE"
SOURCE_NAME: Final = "SOURCE.json"
CONVERTER_REPOSITORY: Final = "https://github.com/pantafive/gigaam-swift"
CATALOG_NAME: Final = "catalog.json"
TOOLS_DIRECTORY: Final = Path(__file__).parent.parent
VAD_DIRECTORY: Final = "vad"
MODEL_FILES: Final = frozenset(
    {
        MANIFEST_NAME,
        WEIGHTS_NAME,
        LICENSE_NAME,
        SOURCE_NAME,
        f"{VAD_DIRECTORY}/{MANIFEST_NAME}",
        f"{VAD_DIRECTORY}/{WEIGHTS_NAME}",
    }
)
MODEL_DIRECTORIES: Final = frozenset({VAD_DIRECTORY})
CHUNK_BYTES: Final = 1 << 20
DOWNLOAD_TIMEOUT: Final = 60


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """A reference model by its name in the gigaam package, and the SHA-256 of every file it loads."""

    name: str
    digests: dict[str, str]

    @property
    def path(self) -> str:
        return f"{self.name}.ckpt"


@dataclass(frozen=True, slots=True)
class CatalogModel:
    """A model of the library's catalog; `single_head_style` names the style of a v3 model's only head."""

    identifier: str
    checkpoint: Checkpoint
    single_head_style: str


VAD: Final = Checkpoint("vad", {"vad.ckpt": "b0673c0184bc30c4839e6e878d1a9d70c86fa538a29e55b24c382ddcb9afb2bf"})
CATALOG: Final = (
    CatalogModel(
        "v3-ctc",
        Checkpoint("v3_ctc", {"v3_ctc.ckpt": "a20a9b5b8ed929c4a60141753cd3dd1284138879a46fb4a1cef6430ec019a02f"}),
        "raw",
    ),
    CatalogModel(
        "v3-rnnt",
        Checkpoint("v3_rnnt", {"v3_rnnt.ckpt": "6b902433bfdc707c0995f3cb94f033bddc16bd5d0a1cf3bf0ff10d6b5e36ed12"}),
        "raw",
    ),
    CatalogModel(
        "v3-e2e-ctc",
        Checkpoint(
            "v3_e2e_ctc",
            {
                "v3_e2e_ctc.ckpt": "73e27ec8f904e486ab063d5bb7c6ab701838b7e5a967ee79b71ccc5aefde146f",
                "v3_e2e_ctc_tokenizer.model": "0b9a1960898fbfdf5424ab852ea17445eb3da960fba23e977ff100eb0054fbc8",
            },
        ),
        "formatted",
    ),
    CatalogModel(
        "v3-e2e-rnnt",
        Checkpoint(
            "v3_e2e_rnnt",
            {
                "v3_e2e_rnnt.ckpt": "f60c62fe45902d967000770a12f260de7c5ac4d4b8e5e852f1df8c548e3958b5",
                "v3_e2e_rnnt_tokenizer.model": "828c12c991019eef952a960661f25a92d6ad279591e2ea466b4aeddf1d20a18a",
            },
        ),
        "formatted",
    ),
    CatalogModel(
        "v4-ctc",
        Checkpoint("v4_ctc", {"v4_ctc.ckpt": "ba841f31bfbaaadb0bf6501549e6875d5881b77285ba68e1479b381e74d32ba3"}),
        "formatted",
    ),
    CatalogModel(
        "v4-rnnt",
        Checkpoint(
            "v4_rnnt",
            {
                "v4_rnnt.ckpt": "3b44d3f09af3619e5a36efa86debc2807158e077457d41f683b9155ca7bd5f19",
                "v4_rnnt_e2e_tokenizer.model": "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
                "v4_rnnt_raw_tokenizer.model": "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
            },
        ),
        "formatted",
    ),
    CatalogModel(
        "multilingual-v2-rnnt",
        Checkpoint(
            "multilingual_v2_rnnt",
            {
                "multilingual_v2_rnnt.ckpt": "dc962fb3c9f975bf3add59820a516256aa6f8dac29d4d2274120f6b2df360464",
                "multilingual_v2_rnnt_e2e_tokenizer.model": (
                    "3b049685e51a893350452f31613b47f4bd7640857f53facdf32266de82df3c0a"
                ),
                "multilingual_v2_rnnt_raw_tokenizer.model": (
                    "c51fe228b747218891e3facdaeda12957065f4238452c377f38f76d3c2d4c423"
                ),
            },
        ),
        "formatted",
    ),
)


class Converter:
    """Converts catalog models from the reference files in `cache` into model directories under `output`."""

    def __init__(self, cache: Path, output: Path, base_url: str = REFERENCE_URL) -> None:
        self.cache = cache
        self.output = output
        self.base_url = base_url

    def fetch(self, checkpoint: Checkpoint) -> None:
        """Downloads the files of `checkpoint` that the cache lacks and verifies each against its pinned digest.

        The cache is shared with the reference loader, which trusts its files by name, so a download keeps a
        temporary name until its digest matches. Files already in the cache are verified again on every call.
        """
        self.cache.mkdir(parents=True, exist_ok=True)

        for name, expected in checkpoint.digests.items():
            path = self.cache / name
            if path.exists():
                _require_digest(path, expected)
                continue

            partial = path.with_name(f"{name}.partial")

            try:
                with (
                    urllib.request.urlopen(f"{self.base_url}/{name}", timeout=DOWNLOAD_TIMEOUT) as source,
                    partial.open("wb") as output,
                ):
                    while chunk := source.read(CHUNK_BYTES):
                        output.write(chunk)

                _require_digest(partial, expected)
                partial.rename(path)
            finally:
                partial.unlink(missing_ok=True)

    def load(self, checkpoint: Checkpoint) -> nn.Module:
        """The reference model of `checkpoint`, loaded from its pinned files alone.

        gigaam unpickles a file named like the model in the working directory before looking in its cache, so such
        a file stops the load. The model loads from a directory of links to the verified files, and a file it adds
        there beyond them fails the load instead of being trusted.
        """
        require_no_local_file(checkpoint.name)
        self.fetch(checkpoint)

        with tempfile.TemporaryDirectory(dir=self.cache) as directory:
            root = Path(directory)

            for name in checkpoint.digests:
                os.link(self.cache / name, root / name)

            model = gigaam.load_model(checkpoint.name, fp16_encoder=False, device="cpu", download_root=directory)
            unpinned = sorted(path.name for path in root.iterdir() if path.name not in checkpoint.digests)

        if unpinned:
            raise ValueError(f"loading {checkpoint.name} read the unpinned files {unpinned}")

        return model

    def convert(self, entry: CatalogModel) -> dict[str, dict]:
        """Converts one catalog model with the detector into `output/<identifier>` and returns its files.

        The directory is written and verified under a temporary name inside `output` and then renamed, so a failed
        conversion leaves the previous one in place.
        """
        directory = self.output / entry.identifier
        staging = self.output / f".{entry.identifier}.partial"
        shutil.rmtree(staging, ignore_errors=True)

        try:
            self.write(entry, staging)

            written = files(staging)
            entries = {path.relative_to(staging).as_posix() for path in staging.rglob("*")}
            unexpected = sorted(entries - MODEL_FILES - MODEL_DIRECTORIES)
            missing = sorted(MODEL_FILES - written.keys())

            if unexpected or missing:
                raise ValueError(f"{staging} holds the unexpected entries {unexpected} and lacks {missing}")

            replace(staging, directory)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        return written

    def recover(self) -> None:
        """Finishes what a killed conversion left in `output`.

        A model directory moved aside with no new one in its place is restored; other temporary directories and
        files are removed.
        """

        for entry in CATALOG:
            directory = self.output / entry.identifier
            previous = directory.with_name(f".{entry.identifier}.previous")

            if previous.is_dir() and not directory.exists():
                previous.rename(directory)

            shutil.rmtree(previous, ignore_errors=True)
            shutil.rmtree(directory.with_name(f".{entry.identifier}.partial"), ignore_errors=True)

        (self.output / f".{CATALOG_NAME}.partial").unlink(missing_ok=True)

    def catalog(self) -> dict[str, dict]:
        """The format version and files of every model directory in `output`, read from disk."""
        catalog = {}

        for entry in CATALOG:
            directory = self.output / entry.identifier
            if not directory.exists():
                continue

            written = files(directory)
            stale = ValueError(f"{directory} is not a format {FORMAT_VERSION} conversion; convert it again")

            if written.keys() != MODEL_FILES:
                raise stale

            versions = {
                json.loads((directory / name).read_text(encoding="utf-8")).get("format_version")
                for name in (MANIFEST_NAME, f"{VAD_DIRECTORY}/{MANIFEST_NAME}")
            }

            if versions != {FORMAT_VERSION}:
                raise stale

            catalog[entry.identifier] = {"format_version": FORMAT_VERSION, "files": written}

        return catalog

    def write(self, entry: CatalogModel, directory: Path) -> None:
        """Writes and verifies the directory of one catalog model with the detector."""

        for checkpoint in (entry.checkpoint, VAD):
            model = self.load(checkpoint)
            state = checkpoint_state(self.cache / checkpoint.path)
            dtypes = stored_dtypes(state)

            if checkpoint == VAD:
                target = directory / VAD_DIRECTORY
                converted = ConvertedModel.from_vad(model, dtypes)
            else:
                target = directory
                converted = ConvertedModel.from_asr(model, entry.identifier, entry.single_head_style, dtypes)

            converted.write(target)
            verify(target / WEIGHTS_NAME, model, state)

        license_text = importlib.metadata.distribution("gigaam").read_text("licenses/LICENSE")
        if license_text is None:
            raise FileNotFoundError("the installed gigaam package has no licenses/LICENSE")

        (directory / LICENSE_NAME).write_text(license_text, encoding="utf-8")
        record = Provenance.record(self.base_url, [entry.checkpoint, VAD])
        (directory / SOURCE_NAME).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def replace(staging: Path, directory: Path) -> None:
    """Moves `staging` to `directory`, deleting a previous `directory` only once the new one is in place."""

    if directory.is_symlink():
        raise ValueError(f"{directory} is a symbolic link; remove it or convert into its target")

    previous = directory.with_name(f".{directory.name}.previous")
    shutil.rmtree(previous, ignore_errors=True)

    if directory.exists():
        directory.rename(previous)

    try:
        staging.rename(directory)
    except BaseException:
        if previous.exists():
            previous.rename(directory)

        raise

    shutil.rmtree(previous, ignore_errors=True)


class Provenance:
    """Where a converted model directory comes from: the reference files, the gigaam package and the converter."""

    @staticmethod
    def record(base_url: str, checkpoints: list[Checkpoint]) -> dict:
        """The source record of a model directory converted from `checkpoints` downloaded from `base_url`."""
        return {
            "files": {
                name: {"url": f"{base_url}/{name}", "sha256": digest}
                for checkpoint in checkpoints
                for name, digest in checkpoint.digests.items()
            },
            "reference": Provenance.reference(),
            "converter": Provenance.converter(),
        }

    @staticmethod
    def reference() -> dict:
        """The pinned repository and commit of gigaam, once its PEP 610 record shows the installed package is them.

        A local or other source would put a path or an unreviewed commit into a published record.
        """
        record = importlib.metadata.distribution("gigaam").read_text("direct_url.json")
        origin = json.loads(record) if record else {}
        installed = (origin.get("url"), origin.get("vcs_info", {}).get("commit_id"))

        if installed != (GIGAAM_REPOSITORY, GIGAAM_REVISION):
            raise RuntimeError(f"gigaam is installed from {installed}, not {GIGAAM_REPOSITORY} at {GIGAAM_REVISION}")

        return {"repository": GIGAAM_REPOSITORY, "revision": GIGAAM_REVISION}

    @staticmethod
    def converter(tools: Path = TOOLS_DIRECTORY) -> dict:
        """The commit of the checkout holding `tools` that converted, and whether `tools` differed from it.

        Untracked files under `tools` count as a difference, since the converter may import them.
        """

        try:
            revision = Provenance._git(tools, "rev-parse", "HEAD").strip()
            changes = Provenance._git(tools, "status", "--porcelain", "--untracked-files=all", "--", str(tools))
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(f"the converter must run from a git checkout of {CONVERTER_REPOSITORY}") from error

        return {"repository": CONVERTER_REPOSITORY, "revision": revision, "modified": bool(changes.strip())}

    @staticmethod
    def _git(directory: Path, *arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(directory), *arguments], capture_output=True, text=True, check=True
        ).stdout


def require_no_local_file(name: str) -> None:
    """Fails when gigaam would load `name` from the working directory, unpickling it unchecked."""

    if Path(name).expanduser().is_file():
        raise FileExistsError(f"{Path(name).resolve()} would be unpickled unchecked in place of the {name} model")


def _require_digest(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path} has SHA-256 {actual}, not the pinned {expected}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)

    return digest.hexdigest()


def checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    """The tensors of a checkpoint as stored, before the reference loader converts any of them.

    Checkpoints are pickles; callers load only files whose SHA-256 matches a pinned digest.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    return checkpoint["state_dict"]


def stored_dtypes(state: Mapping[str, torch.Tensor]) -> dict[str, np.dtype]:
    return {name: torch.empty(0, dtype=tensor.dtype).numpy().dtype for name, tensor in state.items()}


def verify(weights: Path, model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    """Fails unless `weights` holds every tensor of `state` with its dtype and bits, kernels channels last."""
    convolutions = {name for name, module in model.named_modules() if isinstance(module, nn.Conv1d | nn.Conv2d)}

    written = load_file(str(weights))
    if written.keys() != state.keys():
        raise ValueError(f"{weights} has tensors {sorted(written.keys() ^ state.keys())} unlike the checkpoint")

    for name, tensor in state.items():
        array = written[name]

        module, _, parameter = name.rpartition(".")
        if module in convolutions and parameter == "weight":
            array = np.moveaxis(array, -1, 1)

        expected = tensor.numpy()
        if array.dtype != expected.dtype or array.shape != expected.shape or array.tobytes() != expected.tobytes():
            raise ValueError(f"{weights} changed {name}")


def files(directory: Path) -> dict[str, dict]:
    """The size and SHA-256 of every file under `directory`, by path relative to it."""
    return {
        path.relative_to(directory).as_posix(): {"size": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    identifiers = [entry.identifier for entry in CATALOG]
    parser.add_argument("models", nargs="*", choices=identifiers, metavar="MODEL", help="default: every model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    arguments = parser.parse_args()
    torch.set_grad_enabled(False)
    converter = Converter(arguments.cache, arguments.output)
    arguments.output.mkdir(parents=True, exist_ok=True)
    converter.recover()

    for entry in CATALOG:
        if not arguments.models or entry.identifier in arguments.models:
            size = sum(file["size"] for file in converter.convert(entry).values())
            print(f"{entry.identifier}: {size} bytes")

    catalog_path = arguments.output / CATALOG_NAME
    partial = catalog_path.with_name(f".{CATALOG_NAME}.partial")
    partial.write_text(json.dumps(converter.catalog(), indent=2) + "\n", encoding="utf-8")
    partial.replace(catalog_path)
