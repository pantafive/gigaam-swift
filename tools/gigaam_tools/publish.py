"""Publication of converted models on Hugging Face, and the catalog of the library that pins them.

uv run gigaam-publish --output DIR      # upload the models gigaam-convert wrote into DIR, rewrite ModelCatalog.swift

Each model goes to the private repository pantafive/gigaam-<identifier>-mlx as one commit holding the files that
`catalog.json` lists and a model card. Only conversions from a commit of `origin/main` with `modified: false` are
uploaded. A model whose files other than `SOURCE.json` match its last published revision keeps that revision, so a
reconversion from a later converter commit publishes nothing new. The size and SHA-256 that the Hub reports for every
file must match `catalog.json`. The revisions are recorded in `published.json` under DIR, which also lets a killed
run continue, and `Sources/GigaAM/Store/ModelCatalog.swift` is written from that record. Uploading needs a Hugging
Face login with write access (`hf auth login`).
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from huggingface_hub import CommitOperationAdd, HfApi

from gigaam_tools.convert import CATALOG, CATALOG_NAME, GIGAAM_REPOSITORY, SOURCE_NAME, TOOLS_DIRECTORY

OWNER: Final = "pantafive"
LIBRARY: Final = "https://github.com/pantafive/gigaam-swift"
CARD_NAME: Final = "README.md"
PUBLISHED_NAME: Final = "published.json"
SWIFT_CATALOG: Final = TOOLS_DIRECTORY.parent / "Sources" / "GigaAM" / "Store" / "ModelCatalog.swift"
MAIN_BRANCH: Final = "origin/main"


@dataclass(frozen=True, slots=True)
class ModelCard:
    """What the model card says about one catalog model."""

    title: str
    summary: str
    languages: tuple[str, ...]
    base_model: str


V3_BASE: Final = "ai-sage/GigaAM-v3"
V4_BASE: Final = "ai-sage/GigaAM-v4"
RAW_V3: Final = "Russian, lowercase text without punctuation."
FORMATTED_V3: Final = "Russian text with punctuation, casing and digits."
MULTILINGUAL_LANGUAGES: Final = (
    "ru",
    "en",
    "kk",
    "ky",
    "uz",
    "be",
    "fr",
    "es",
    "ba",
    "ka",
    "hy",
    "ro",
    "tk",
    "az",
    "tg",
    "de",
    "it",
    "nl",
    "pl",
    "pt",
    "tt",
)
CARDS: Final = {
    "v3-ctc": ModelCard("GigaAM v3 CTC", f"GigaAM v3 with a character CTC decoder: {RAW_V3}", ("ru",), V3_BASE),
    "v3-rnnt": ModelCard("GigaAM v3 RNN-T", f"GigaAM v3 with an RNN-T decoder: {RAW_V3}", ("ru",), V3_BASE),
    "v3-e2e-ctc": ModelCard(
        "GigaAM v3 E2E CTC", f"GigaAM v3 end-to-end with a CTC decoder: {FORMATTED_V3}", ("ru",), V3_BASE
    ),
    "v3-e2e-rnnt": ModelCard(
        "GigaAM v3 E2E RNN-T", f"GigaAM v3 end-to-end with an RNN-T decoder: {FORMATTED_V3}", ("ru",), V3_BASE
    ),
    "v4-ctc": ModelCard(
        "GigaAM v4 CTC",
        "GigaAM v4 with CTC decoders: Russian and English, formatted and raw text, streaming.",
        ("ru", "en"),
        V4_BASE,
    ),
    "v4-rnnt": ModelCard(
        "GigaAM v4 RNN-T",
        "GigaAM v4 with RNN-T decoders: Russian and English, formatted and raw text, streaming. The most accurate "
        "model of the catalog.",
        ("ru", "en"),
        V4_BASE,
    ),
    "multilingual-v2-rnnt": ModelCard(
        "GigaAM Multilingual v2 RNN-T",
        "GigaAM Multilingual v2 with RNN-T decoders: 21 languages detected automatically, formatted and raw text, "
        "streaming.",
        MULTILINGUAL_LANGUAGES,
        "ai-sage/GigaAM-Multilingual-v2",
    ),
}


def repository(identifier: str) -> str:
    return f"{OWNER}/gigaam-{identifier}-mlx"


def card_text(identifier: str, source: dict) -> str:
    """The README.md of the model's repository, from the model's `SOURCE.json`."""
    card = CARDS[identifier]
    sources = ", ".join(f"`{name}`" for name in source["files"] if name != "vad.ckpt")
    reference = source["reference"]
    converter = source["converter"]
    languages = "".join(f"  - {language}\n" for language in card.languages)

    return f"""---
license: mit
language:
{languages}pipeline_tag: automatic-speech-recognition
base_model: {card.base_model}
tags:
  - mlx
  - gigaam
---

# {card.title} for gigaam-swift

{card.summary}

The weights are converted for [gigaam-swift]({LIBRARY}), which runs them on Apple Silicon with MLX. Load them
through the library: it downloads the revision it pins and checks the size and SHA-256 of every file.

## Source

- Source files: {sources} of [GigaAM]({GIGAAM_REPOSITORY}), and `vad.ckpt`, the GigaAM voice activity detector, in
  `vad/`. `SOURCE.json` lists the URL and SHA-256 of each.
- Reference code: [GigaAM at {reference["revision"][:7]}]({reference["repository"]}/tree/{reference["revision"]}).
- Converter: `gigaam-convert` of gigaam-swift at
  [{converter["revision"][:7]}]({converter["repository"]}/tree/{converter["revision"]}). Every tensor keeps the
  dtype of the checkpoint and is compared with it bit for bit.

## License

MIT, as GigaAM: see `LICENSE`.
"""


class MainBranch:
    """The commits of `origin/main` in the checkout that holds the tools."""

    def __init__(self, checkout: Path = TOOLS_DIRECTORY) -> None:
        self.checkout = checkout

    def contains(self, revision: str) -> bool:
        command = ["git", "-C", str(self.checkout), "merge-base", "--is-ancestor", revision, MAIN_BRANCH]
        return subprocess.run(command, capture_output=True, check=False).returncode == 0


class Publisher:
    """Uploads the converted models under `output` and records the revision of each in `published.json`."""

    def __init__(self, api: HfApi, output: Path, main: MainBranch) -> None:
        self.api = api
        self.output = output
        self.main = main
        self.catalog = json.loads((output / CATALOG_NAME).read_text(encoding="utf-8"))
        record = output / PUBLISHED_NAME
        self.published = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}

    def publish_all(self) -> dict[str, dict]:
        missing = sorted({entry.identifier for entry in CATALOG} - self.catalog.keys())
        if missing:
            raise ValueError(f"{self.output} lacks {missing}; convert them first")

        for entry in CATALOG:
            self.publish(entry.identifier)

        return self.published

    def publish(self, identifier: str) -> None:
        files = self.catalog[identifier]["files"]
        previous = self.published.get(identifier)

        if previous is not None and _without_source(previous["files"]) == _without_source(files):
            print(f"{identifier}: unchanged, keeps {previous['revision']}")
            return

        directory = self.output / identifier
        source = json.loads((directory / SOURCE_NAME).read_text(encoding="utf-8"))

        converter = source["converter"]
        if converter["modified"] or not self.main.contains(converter["revision"]):
            raise ValueError(
                f"{identifier} was converted at {converter['revision']} (modified: {converter['modified']}); "
                f"publish only conversions from a commit of {MAIN_BRANCH} without changes"
            )

        name = repository(identifier)
        self.api.create_repo(name, repo_type="model", private=True, exist_ok=True)
        operations = [CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(directory / path)) for path in files]
        operations.append(
            CommitOperationAdd(path_in_repo=CARD_NAME, path_or_fileobj=card_text(identifier, source).encode())
        )
        commit = self.api.create_commit(
            name, operations, commit_message=f"Add {identifier} converted at {converter['revision'][:7]}"
        )
        self.verify(name, commit.oid, files)
        self.published[identifier] = {"repository": name, "revision": commit.oid, "files": files}
        self.save()
        print(f"{identifier}: {name} at {commit.oid}")

    def verify(self, name: str, revision: str, files: dict[str, dict]) -> None:
        """Checks the size and SHA-256 the Hub holds for each file; small files without LFS are downloaded."""
        stored = {
            item.path: item
            for item in self.api.list_repo_tree(name, revision=revision, recursive=True, expand=True)
            if hasattr(item, "size")
        }

        with tempfile.TemporaryDirectory() as scratch:
            for path, expected in files.items():
                item = stored.get(path)
                if item is None or item.size != expected["size"]:
                    raise ValueError(f"{name} at {revision}: {path} is missing or has the wrong size")

                if item.lfs is not None:
                    digest = item.lfs.sha256
                else:
                    downloaded = self.api.hf_hub_download(name, path, revision=revision, local_dir=scratch)
                    digest = hashlib.sha256(Path(downloaded).read_bytes()).hexdigest()

                if digest != expected["sha256"]:
                    raise ValueError(f"{name} at {revision}: {path} has SHA-256 {digest}, not {expected['sha256']}")

    def save(self) -> None:
        record = self.output / PUBLISHED_NAME
        partial = record.with_name(f".{PUBLISHED_NAME}.partial")
        partial.write_text(json.dumps(self.published, indent=2) + "\n", encoding="utf-8")
        partial.replace(record)


def _without_source(files: dict[str, dict]) -> dict[str, dict]:
    return {path: file for path, file in files.items() if path != SOURCE_NAME}


def swift_catalog(published: dict[str, dict]) -> str:
    """The source of `ModelCatalog.swift` that pins the published revisions, in the layout swift-format keeps."""
    releases = []

    for entry in CATALOG:
        release = published[entry.identifier]
        files = "".join(
            f"                    File(\n"
            f'                        path: "{path}",\n'
            f"                        size: {file['size']:_},\n"
            f'                        sha256: "{file["sha256"]}",\n'
            f"                    ),\n"
            for path, file in sorted(release["files"].items())
        )
        releases.append(
            f"            release(\n"
            f'                "{entry.identifier}",\n'
            f'                revision: "{release["revision"]}",\n'
            f"                files: [\n{files}                ],\n"
            f"            ),\n"
        )

    return f"""import Foundation

/// The release of each catalog model that this library version pins, by model identifier.
///
/// Each release is a revision of the model's repository `pantafive/gigaam-<identifier>-mlx` on Hugging Face, which
/// holds the directory that `gigaam-convert` wrote; `gigaam-publish` uploads it and writes this file.
enum ModelCatalog {{  // swiftlint:disable:this type_body_length
    private typealias File = ModelRelease.File

    static let releases: [String: ModelRelease] = Dictionary(
        uniqueKeysWithValues: [
{"".join(releases)}        ].compactMap {{ $0 }}
    )

    /// The release of `identifier` at `revision` of its Hugging Face repository; `nil` only for an identifier that
    /// cannot be part of a URL, which `CatalogRulesTests` reports as a model without a release.
    private static func release(_ identifier: String, revision: String, files: [File]) -> (String, ModelRelease)? {{
        guard
            let base = URL(string: "https://huggingface.co/{OWNER}/gigaam-\\(identifier)-mlx/resolve/\\(revision)")
        else {{
            return nil
        }}
        return (identifier, ModelRelease(identifier: identifier, revision: revision, baseURL: base, files: files))
    }}
}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="the output directory of gigaam-convert")
    arguments = parser.parse_args()
    published = Publisher(HfApi(), arguments.output, MainBranch()).publish_all()
    SWIFT_CATALOG.write_text(swift_catalog(published), encoding="utf-8")
    print(f"Wrote {SWIFT_CATALOG}")
