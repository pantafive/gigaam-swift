"""Reference transcripts of the real GigaAM models, for the tier 2 tests in `Tests/GigaAMModelTests`.

uv run gigaam-reference    # downloads the pinned checkpoints into ~/.cache/gigaam when they are missing
"""

import argparse
import json
import tempfile
from pathlib import Path
from typing import Final

import numpy as np
import soundfile
import torch
from gigaam.streaming import GigaAMStreaming

from .clips import SAMPLE_RATE, read_wav
from .convert import CATALOG, DEFAULT_CACHE, VAD, CatalogModel, Converter, require_no_local_file
from .fixtures import LANGUAGE_HINT, STREAMING_CLIP, STREAMING_PACKET_SAMPLES, segment_entry, word_entry

REAL_MODEL_OUTPUT: Final = Path(__file__).resolve().parents[2] / "Tests" / "GigaAMModelTests" / "Fixtures"
AUDIO_DIRECTORY: Final = Path(__file__).resolve().parents[2] / "Tests" / "GigaAMTests" / "Fixtures" / "audio"
CLIPS: Final = ("ru-short", "en-short", "ru-long")
GAP_SECONDS: Final = 1.5
# The reference names the outputs of a two-head v4 model by their text style.
HEAD_STYLES: Final = {"e2e": "formatted", "raw": "raw"}


class RealModelReference:
    """Recognizes the speech clips, and the clips joined by pauses, with every real model of the catalog and style.

    The clips are recognized whole by `transcribe`, and models with language conditioning recognize them again with
    `LANGUAGE_HINT`. The joined clip goes through `transcribe_longform` with the real VAD, one segment per batch as
    the library recognizes them. Models that stream also recognize one clip with
    `GigaAMStreaming` in packets shorter than the shortest chunk, so the reference encodes one chunk per call as the
    library does.
    """

    def __init__(self, cache: Path = DEFAULT_CACHE, output: Path = REAL_MODEL_OUTPUT) -> None:
        self.converter = Converter(cache, output)
        self.output = output

    def write(self) -> None:
        gap = np.zeros(round(GAP_SECONDS * SAMPLE_RATE), np.float32)
        parts = []

        for clip in CLIPS:
            parts += [read_wav(AUDIO_DIRECTORY / f"{clip}.wav"), gap]

        # Long-form recognition loads the detector by name from gigaam's default cache.
        require_no_local_file(VAD.name)
        Converter(DEFAULT_CACHE, self.output).fetch(VAD)

        models = {}

        with tempfile.TemporaryDirectory() as directory:
            joined = Path(directory) / "joined.wav"
            soundfile.write(str(joined), np.concatenate(parts[:-1]), SAMPLE_RATE, subtype="PCM_16")

            for entry in CATALOG:
                models[entry.identifier] = self._transcripts(entry, joined)

        reference = {"clips": list(CLIPS), "gap_seconds": GAP_SECONDS, "models": models}
        self.output.mkdir(parents=True, exist_ok=True)
        text = json.dumps(reference, ensure_ascii=False, indent=1)
        (self.output / "reference.json").write_text(text + "\n", encoding="utf-8")

    def _transcripts(self, entry: CatalogModel, joined: Path) -> dict:
        """The transcripts of one model by style: `formatted`, `raw` or both."""
        model = self.converter.load(entry.checkpoint)
        styles: dict = {}

        for clip in CLIPS:
            results = self._by_style(
                entry, model.transcribe(str(AUDIO_DIRECTORY / f"{clip}.wav"), word_timestamps=True)
            )

            for style, result in results.items():
                clips = styles.setdefault(style, {"clips": {}})["clips"]
                clips[clip] = self._clip_entry(result)

        for style, hinted in self._hints(entry, model).items():
            styles[style]["hints"] = hinted

        longform = model.transcribe_longform(str(joined), word_timestamps=True, fr_batch_size=1)

        for style, result in self._by_style(entry, longform).items():
            styles[style]["joined"] = [segment_entry(segment) for segment in result.segments]

        for style, streamed in self._streaming(entry, model).items():
            styles[style]["streaming"] = streamed

        return styles

    def _hints(self, entry: CatalogModel, model: object) -> dict:
        """The clips recognized with `LANGUAGE_HINT`, by style and tag; empty without language conditioning."""

        if getattr(model, "language_embedding", None) is None:
            return {}

        styles: dict = {}

        for clip in CLIPS:
            path = str(AUDIO_DIRECTORY / f"{clip}.wav")
            results = self._by_style(entry, model.transcribe(path, word_timestamps=True, language=LANGUAGE_HINT))

            for style, result in results.items():
                styles.setdefault(style, {}).setdefault(LANGUAGE_HINT, {})[clip] = self._clip_entry(result)

        return styles

    @staticmethod
    def _clip_entry(result: object) -> dict:
        return {"text": result.text, "words": [word_entry(word) for word in result.words]}

    def _streaming(self, entry: CatalogModel, model: object) -> dict:
        """The text and words of every packet and of the flush, by style and lookahead in milliseconds."""
        streaming = model.cfg.get("streaming")

        if streaming is None:
            return {}

        samples = torch.from_numpy(read_wav(AUDIO_DIRECTORY / f"{STREAMING_CLIP}.wav"))
        styles: dict = {}

        for context in streaming.contexts:
            lookahead = int(context.future_context_ms)
            stream = GigaAMStreaming(model, future_context_ms=lookahead, word_timestamps=True)
            packets = [stream.transcribe_partial(packet) for packet in samples.split(STREAMING_PACKET_SAMPLES)]
            packets.append(stream.flush())

            for packet in packets:
                for style, result in self._by_style(entry, packet).items():
                    recording = styles.setdefault(style, {}).setdefault(
                        str(lookahead),
                        {"packet_samples": STREAMING_PACKET_SAMPLES, "clip": STREAMING_CLIP, "packets": []},
                    )
                    words = [word_entry(word) for word in result.words]
                    recording["packets"].append({"text": result.text, "words": words})

        return styles

    @staticmethod
    def _by_style(entry: CatalogModel, result: object) -> dict:
        """The reference result of each head by style; a v3 model returns its one head's result bare."""

        if isinstance(result, dict):
            return {HEAD_STYLES[head]: value for head, value in result.items()}

        return {entry.single_head_style: result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=REAL_MODEL_OUTPUT)
    arguments = parser.parse_args()
    RealModelReference(arguments.cache, arguments.output).write()
