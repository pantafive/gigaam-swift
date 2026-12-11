import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

from gigaam_tools.convert import CATALOG, CATALOG_NAME, SOURCE_NAME
from gigaam_tools.publish import CARD_NAME, CARDS, PUBLISHED_NAME, Publisher, card_text, swift_catalog

CONVERTER_REVISION: Final = "6" * 40
LFS_THRESHOLD: Final = 16
WEIGHTS: Final = "model.safetensors"


@dataclass(frozen=True)
class Lfs:
    sha256: str


@dataclass(frozen=True)
class StoredFile:
    path: str
    size: int
    lfs: Lfs | None


@dataclass(frozen=True)
class Commit:
    oid: str


class FakeHub:
    """Keeps commits in memory; files above `LFS_THRESHOLD` bytes report their digest as LFS files do, smaller ones
    are downloaded, as `vad/model.safetensors` of `Conversion` is."""

    def __init__(self) -> None:
        self.repositories: dict[str, dict] = {}
        self.commits: dict[str, dict[str, bytes]] = {}
        self.corrupt: str | None = None

    def create_repo(self, name: str, repo_type: str, private: bool, exist_ok: bool) -> None:
        assert repo_type == "model" and private and exist_ok
        self.repositories.setdefault(name, {})

    def create_commit(self, name: str, operations: list, commit_message: str) -> Commit:
        contents = {}

        for operation in operations:
            source = operation.path_or_fileobj
            contents[operation.path_in_repo] = source if isinstance(source, bytes) else Path(source).read_bytes()

        if self.corrupt in contents:
            original = contents[self.corrupt]
            contents[self.corrupt] = bytes([original[0] ^ 1]) + original[1:]

        oid = hashlib.sha1(f"{name} {len(self.commits)}".encode()).hexdigest()
        self.commits[oid] = contents

        return Commit(oid)

    def list_repo_tree(self, name: str, revision: str, recursive: bool, expand: bool) -> list[StoredFile]:
        stored = []

        for path, content in self.commits[revision].items():
            digest = hashlib.sha256(content).hexdigest()
            stored.append(StoredFile(path, len(content), Lfs(digest) if len(content) > LFS_THRESHOLD else None))

        return stored

    def hf_hub_download(self, name: str, path: str, revision: str, local_dir: str) -> str:
        target = Path(local_dir) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.commits[revision][path])

        return str(target)


class FakeMain:
    def __init__(self, contains: bool = True) -> None:
        self.answer = contains

    def contains(self, revision: str) -> bool:
        return self.answer


class Conversion:
    """A gigaam-convert output with small files in every model directory."""

    def __init__(self, root: Path, modified: bool = False) -> None:
        self.root = root

        for entry in CATALOG:
            directory = root / entry.identifier
            (directory / "vad").mkdir(parents=True)
            source = {
                "files": {f"{entry.checkpoint.name}.ckpt": {}, "vad.ckpt": {}},
                "reference": {"repository": "https://github.com/salute-developers/GigaAM", "revision": "3" * 40},
                "converter": {
                    "repository": "https://github.com/pantafive/gigaam-swift",
                    "revision": CONVERTER_REVISION,
                    "modified": modified,
                },
            }
            (directory / SOURCE_NAME).write_text(json.dumps(source), encoding="utf-8")
            (directory / WEIGHTS).write_bytes(f"weights of {entry.identifier}".encode())
            (directory / "vad" / WEIGHTS).write_bytes(b"vad weights")

        self.write_catalog()

    def write_catalog(self) -> None:
        catalog = {}

        for entry in CATALOG:
            directory = self.root / entry.identifier
            files = {
                path.relative_to(directory).as_posix(): {
                    "size": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                for path in sorted(directory.rglob("*"))
                if path.is_file()
            }
            catalog[entry.identifier] = {"format_version": 2, "files": files}

        (self.root / CATALOG_NAME).write_text(json.dumps(catalog), encoding="utf-8")

    def published(self) -> dict:
        return json.loads((self.root / PUBLISHED_NAME).read_text(encoding="utf-8"))


@pytest.fixture
def hub():
    return FakeHub()


def test_every_model_is_published_once_with_its_card(tmp_path, hub):
    conversion = Conversion(tmp_path)

    Publisher(hub, tmp_path, FakeMain()).publish_all()

    published = conversion.published()
    assert set(published) == {entry.identifier for entry in CATALOG}
    assert len(hub.commits) == len(CATALOG)
    release = published["v4-rnnt"]
    assert release["repository"] == "pantafive/gigaam-v4-rnnt-mlx"
    stored = hub.commits[release["revision"]]
    assert set(stored) == {SOURCE_NAME, WEIGHTS, f"vad/{WEIGHTS}", CARD_NAME}
    assert CONVERTER_REVISION[:7] in stored[CARD_NAME].decode()


def test_a_second_run_publishes_nothing(tmp_path, hub):
    conversion = Conversion(tmp_path)
    Publisher(hub, tmp_path, FakeMain()).publish_all()
    first = conversion.published()

    Publisher(hub, tmp_path, FakeMain()).publish_all()

    assert len(hub.commits) == len(CATALOG)
    assert conversion.published() == first


def test_a_reconversion_that_changes_only_the_source_keeps_the_revision(tmp_path, hub):
    conversion = Conversion(tmp_path)
    Publisher(hub, tmp_path, FakeMain()).publish_all()
    first = conversion.published()
    (tmp_path / "v3-ctc" / SOURCE_NAME).write_text("{}", encoding="utf-8")
    conversion.write_catalog()

    Publisher(hub, tmp_path, FakeMain()).publish_all()

    assert len(hub.commits) == len(CATALOG)
    assert conversion.published()["v3-ctc"]["revision"] == first["v3-ctc"]["revision"]


def test_changed_weights_publish_a_new_revision(tmp_path, hub):
    conversion = Conversion(tmp_path)
    Publisher(hub, tmp_path, FakeMain()).publish_all()
    first = conversion.published()
    (tmp_path / "v3-ctc" / WEIGHTS).write_bytes(b"other weights of v3-ctc")
    conversion.write_catalog()

    Publisher(hub, tmp_path, FakeMain()).publish_all()

    assert len(hub.commits) == len(CATALOG) + 1
    assert conversion.published()["v3-ctc"]["revision"] != first["v3-ctc"]["revision"]
    assert conversion.published()["v4-ctc"] == first["v4-ctc"]


@pytest.mark.parametrize(("modified", "on_main"), [(True, True), (False, False)])
def test_only_clean_conversions_from_main_are_published(tmp_path, hub, modified, on_main):
    Conversion(tmp_path, modified=modified)

    with pytest.raises(ValueError, match="publish only conversions from a commit of origin/main"):
        Publisher(hub, tmp_path, FakeMain(on_main)).publish_all()

    assert not hub.repositories
    assert not (tmp_path / PUBLISHED_NAME).exists()


@pytest.mark.parametrize("path", [WEIGHTS, f"vad/{WEIGHTS}"])
def test_a_file_the_hub_stores_differently_fails_the_model(tmp_path, hub, path):
    Conversion(tmp_path)
    hub.corrupt = path

    with pytest.raises(ValueError, match=f"{path} has SHA-256"):
        Publisher(hub, tmp_path, FakeMain()).publish_all()

    assert not (tmp_path / PUBLISHED_NAME).exists()


def test_the_conversion_must_hold_every_catalog_model(tmp_path, hub):
    Conversion(tmp_path)
    catalog = json.loads((tmp_path / CATALOG_NAME).read_text(encoding="utf-8"))
    del catalog["v4-ctc"]
    (tmp_path / CATALOG_NAME).write_text(json.dumps(catalog), encoding="utf-8")

    with pytest.raises(ValueError, match=r"lacks \['v4-ctc'\]"):
        Publisher(hub, tmp_path, FakeMain()).publish_all()


def test_every_catalog_model_has_a_card():
    assert set(CARDS) == {entry.identifier for entry in CATALOG}


def test_the_card_names_the_sources_and_the_license(tmp_path):
    Conversion(tmp_path)
    source = json.loads((tmp_path / "v3-e2e-ctc" / SOURCE_NAME).read_text(encoding="utf-8"))

    card = card_text("v3-e2e-ctc", source)

    assert card.startswith("---\nlicense: mit\n")
    assert "`v3_e2e_ctc.ckpt`" in card
    assert "base_model: ai-sage/GigaAM-v3" in card
    assert f"/tree/{CONVERTER_REVISION}" in card


def test_the_swift_catalog_pins_every_published_revision(tmp_path, hub):
    conversion = Conversion(tmp_path)
    Publisher(hub, tmp_path, FakeMain()).publish_all()
    published = conversion.published()

    swift = swift_catalog(published)

    for entry in CATALOG:
        release = published[entry.identifier]
        assert f'                "{entry.identifier}",\n                revision: "{release["revision"]}",' in swift

        for file in release["files"].values():
            assert f'sha256: "{file["sha256"]}"' in swift
