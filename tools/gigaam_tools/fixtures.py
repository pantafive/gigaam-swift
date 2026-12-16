"""Golden fixtures for the Swift tests, computed by the reference implementation.

The fixtures are published in gigaam-swift-fixtures; scripts/fetch-fixtures.sh copies them into the test targets.

uv run gigaam-fixtures clips    # cut the LibriVox excerpts into Fixtures/audio
uv run gigaam-fixtures seeds    # search the seed of every tiny model, to pin in tiny.py
uv run gigaam-fixtures tiny     # everything else, from the fetched clips and the pinned seeds
uv run gigaam-fixtures compare --output DIR    # check that the fetched fixtures decode like those in DIR
uv run gigaam-fixtures configurations    # snapshot the reference configurations for the tool tests
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Final

import numpy as np
import soundfile
import torch
from gigaam.preprocess import load_audio
from gigaam.streaming import DecoderStreamState, GigaAMStreaming, decode_frames
from gigaam.timestamps_utils import compute_frame_shift, frames_to_words
from gigaam.vad_utils import segment_audio_file
from safetensors.numpy import load_file, save_file

from .clips import SAMPLE_RATE, SPEECH_CLIPS, read_wav, synthetic_clips
from .configurations import ReferenceConfigurations
from .layout import STYLE_BY_HEAD, WEIGHTS_NAME, ConvertedModel, load_mlx_weights
from .tiny import (
    FEATURE_BUFFERS,
    FIRST_SEED,
    SEED_ATTEMPTS,
    TINY_MODELS,
    DecisionRecorder,
    feature_extractor,
    tiny_vad,
)

DEFAULT_OUTPUT: Final = Path(__file__).resolve().parents[2] / "Tests" / "GigaAMTests" / "Fixtures"
TINY_MODEL_CLIPS: Final = ("tone", "noise", "silence", "click", "ru-short", "en-short")
SPEECH_CLIPS_FOR_VARIETY: Final = ("ru-short", "en-short")
MIN_WORDS: Final = 3
MIN_DISTINCT_TOKENS: Final = 5
MAX_TOKENS_PER_FRAME: Final = 1.5
DECISION_CLASSES: Final = 8
STREAMING_CLIP: Final = "ru-short"
STREAMING_PACKET_SAMPLES: Final = 2_400
# The language tag that models with language conditioning also recognize with, besides their default.
LANGUAGE_HINT: Final = "ru-en"
VAD_CLIP: Final = "ru-long"
RESAMPLING_CLIP: Final = "ru-short-44k-stereo"
RESAMPLING_SECONDS: Final = 2
TIME_DIGITS: Final = 6


class FixtureWriter:
    """Computes reference outputs and writes them under one fixtures directory."""

    def __init__(self, output: Path) -> None:
        self.output = output
        self.audio_directory = output / "audio"
        self.clips = synthetic_clips() | {
            clip.name: read_wav(self.audio_directory / f"{clip.name}.wav") for clip in SPEECH_CLIPS
        }

    def write_all(self) -> None:
        torch.set_grad_enabled(False)
        self.write_features()
        for spec in TINY_MODELS:
            self.write_tiny_model(spec)
        self.write_vad()
        self.write_segmentation()
        self.write_long_form()
        self.write_resampling()

    def write_features(self) -> None:
        """Writes the clips and their features with exact and with rounded buffers, and the buffers themselves."""
        tensors = {}
        for name, samples in self.clips.items():
            if name != VAD_CLIP:
                tensors[f"{name}.audio"] = samples
        for buffers in FEATURE_BUFFERS:
            extractor = feature_extractor(buffers)
            mel = extractor.featurizer[0]
            tensors[f"{buffers}.window"] = mel.spectrogram.window.numpy()
            tensors[f"{buffers}.filters"] = mel.mel_scale.fb.numpy()
            for name, samples in self.clips.items():
                if name == VAD_CLIP:
                    continue
                features, _ = extractor(torch.from_numpy(samples)[None], torch.tensor([samples.size]))
                tensors[f"{buffers}.{name}.features"] = features[0].numpy()
        _save(tensors, self.output / "features.safetensors")

    def write_tiny_model(self, spec) -> None:
        """Writes a tiny model at its pinned seed with its outputs and the margin of its closest decision.

        The Swift tests require head outputs within half that margin: outputs that close cannot reverse any decision,
        so a token mismatch always shows up first as an output mismatch.
        """
        model = spec.build(spec.seed, self.calibration())
        recorder = DecisionRecorder(model)
        tensors, expected = self.capture(model, spec.single_head_style, recorder)
        if not _is_varied(expected):
            raise RuntimeError(f"{spec.identifier} is not varied at seed {spec.seed}")

        if getattr(model, "language_embedding", None) is not None:
            hint_tensors, hint = self.capture(model, spec.single_head_style, recorder, LANGUAGE_HINT)
            tensors |= hint_tensors
            expected["hints"] = {LANGUAGE_HINT: hint["recordings"]}

        if hasattr(model.cfg, "streaming"):
            streaming_tensors, expected["streaming"] = self.capture_streaming(model, recorder)
            tensors |= streaming_tensors
        recorder.close()
        expected["long_form"] = self.long_form(model, spec.single_head_style)

        directory = self.output / "tiny" / spec.identifier
        ConvertedModel.from_asr(model, spec.identifier, spec.single_head_style, np.float32).write(directory / "model")
        _save(tensors, directory / "expected.safetensors")
        expected = {
            "seed": spec.seed,
            "feature_buffers": spec.feature_buffers,
            "decision_margin": recorder.smallest,
            **expected,
        }
        _write_json(directory / "expected.json", expected)

    def search_seed(self, spec) -> tuple[int, float, int]:
        """The varied seed whose decisions win by the widest margin, that margin and the number of varied seeds."""
        calibration = self.calibration()
        margins = {}
        for seed in range(FIRST_SEED, FIRST_SEED + SEED_ATTEMPTS):
            margin = self._varied_margin(spec.build(seed, calibration), spec.single_head_style)
            if margin is not None:
                margins[seed] = margin
        if not margins:
            raise RuntimeError(f"no seed of {spec.identifier} is varied")
        seed = max(margins, key=margins.get)
        return seed, margins[seed], len(margins)

    def calibration(self) -> list[torch.Tensor]:
        """The clips that tiny models calibrate their heads on."""
        return [torch.from_numpy(self.clips[name]) for name in TINY_MODEL_CLIPS]

    def _varied_margin(self, model, single_head_style: str) -> float | None:
        """The smallest margin of a model's greedy decisions, or None when it writes too few words on speech."""
        recorder = DecisionRecorder(model)
        _, expected = self.capture(model, single_head_style, recorder)
        varied = _is_varied(expected)
        if varied and hasattr(model.cfg, "streaming"):
            self.capture_streaming(model, recorder)
        recorder.close()
        return recorder.smallest if varied else None

    def write_vad(self) -> None:
        """Writes the VAD's speech probabilities on the long clip.

        Random weights give probabilities near 0.5 with little spread, so they test the numerics of the VAD, not its
        thresholds; the segmentation cases test those.
        """
        model = tiny_vad(FIRST_SEED)
        directory = self.output / "tiny" / "tiny-vad"
        directory.mkdir(parents=True, exist_ok=True)
        probabilities = model.speech_probs(torch.from_numpy(self.clips[VAD_CLIP]))
        ConvertedModel.from_vad(model, np.float32).write(directory / "model")
        _save({f"{VAD_CLIP}.probabilities": probabilities.numpy()}, directory / "expected.safetensors")

    def long_form(self, model, single_head_style: str) -> dict[str, list[dict]]:
        """The segments of the long clip that the reference `transcribe_longform` recognizes, by style.

        The speech probabilities of `LONG_FORM_CASE` replace the VAD, whose random weights decide nothing. Segments
        are recognized one at a time, as the library does, since batches pad the shorter ones.
        """
        path = self.audio_directory / f"{VAD_CLIP}.wav"
        result = model.transcribe_longform(
            str(path),
            word_timestamps=True,
            fr_batch_size=1,
            vad=LONG_FORM_CASE.speech_probabilities,
            **LONG_FORM_CASE.settings,
        )
        results = (
            {STYLE_BY_HEAD[name]: value for name, value in result.items()}
            if isinstance(result, dict)
            else {single_head_style: result}
        )
        return {style: [segment_entry(segment) for segment in value.segments] for style, value in results.items()}

    def write_long_form(self) -> None:
        """Writes the speech probabilities and segment boundaries that the long-form fixtures of tiny models use."""
        _write_json(self.output / "long-form.json", {"clip": VAD_CLIP, **LONG_FORM_CASE.run()})

    def write_resampling(self) -> None:
        """Writes a 44.1 kHz stereo clip, its right channel at half the left, and the samples the reference loads.

        The reference loads every file with ffmpeg, so these samples define its resampling and stereo mixdown.
        """
        path = self.audio_directory / f"{RESAMPLING_CLIP}.wav"
        source = self.audio_directory / "ru-short.wav"
        mix = "aresample=44100,pan=stereo|c0=c0|c1=0.5*c0"
        command = ["ffmpeg", "-v", "error", "-y", "-i", str(source), "-t", str(RESAMPLING_SECONDS), "-af", mix]
        subprocess.run([*command, "-c:a", "pcm_s16le", str(path)], check=True)
        _save({f"{RESAMPLING_CLIP}.samples": load_audio(str(path)).numpy()}, self.output / "resampling.safetensors")

    def write_segmentation(self) -> None:
        cases = [case.run() for case in SEGMENTATION_CASES]
        _write_json(self.output / "segmentation.json", {"step_seconds": SEGMENTATION_STEP_SECONDS, "cases": cases})

    def capture(
        self, model, single_head_style: str, recorder: DecisionRecorder, language: str | None = None
    ) -> tuple[dict[str, np.ndarray], dict]:
        """Recognizes every clip, conditioned on `language` when given; its tensors then start with the tag."""
        tensors = {}
        recordings = {}
        prefix = f"{language}." if language else ""

        for name in TINY_MODEL_CLIPS:
            samples = torch.from_numpy(self.clips[name])[None]
            length = torch.tensor([samples.shape[-1]])
            encoded, encoded_length = model.forward(samples, length, language)
            tensors[f"{prefix}{name}.encoded"] = encoded[0].numpy()
            recordings[name] = {"encoded_length": int(encoded_length[0]), "heads": {}}
            for style, head, decoding in _heads(model, single_head_style):
                text, tokens, frames = decoding.decode(head, encoded, encoded_length)[0]
                tensors |= _decisions(f"{prefix}{name}.{style}", recorder.take(head))
                frame_shift = compute_frame_shift(samples.shape[-1], int(encoded_length[0]))
                words = frames_to_words(decoding.tokenizer, tokens, frames, frame_shift)
                recordings[name]["heads"][style] = {
                    "text": text,
                    "tokens": tokens,
                    "frames": frames,
                    "words": [word_entry(word) for word in words],
                }
        return tensors, {"recordings": recordings}

    def capture_streaming(self, model, recorder: DecisionRecorder) -> tuple[dict[str, np.ndarray], dict]:
        """Streams the streaming clip at every lookahead and records the frames and decisions of every head."""
        samples = torch.from_numpy(self.clips[STREAMING_CLIP])
        tensors = {}
        results = {}
        for context in model.cfg.streaming.contexts:
            lookahead = int(context.future_context_ms)
            stream = GigaAMStreaming(model, future_context_ms=lookahead, word_timestamps=True)
            frames = StreamedFrames(model)
            packets = [stream.transcribe_partial(packet) for packet in samples.split(STREAMING_PACKET_SAMPLES)]
            packets.append(stream.flush())
            tensors[f"streaming.{lookahead}.encoded"] = frames.take()

            for name in model.heads:
                tensors |= _decisions(f"streaming.{lookahead}.{STYLE_BY_HEAD[name]}", recorder.take(model.heads[name]))
            results[str(lookahead)] = {
                "packet_samples": STREAMING_PACKET_SAMPLES,
                "clip": STREAMING_CLIP,
                "heads": {
                    STYLE_BY_HEAD[name]: {
                        "tokens": stream.decoder_states[name].tokens,
                        "frames": stream.decoder_states[name].frames,
                        "packets": [
                            {"text": packet[name].text, "words": [word_entry(word) for word in packet[name].words]}
                            for packet in packets
                        ],
                    }
                    for name in model.heads
                },
            }
        return tensors, results


class StreamedFrames:
    """The frames a stream passes to its heads, as `[width, frames]` like offline encoder outputs.

    The frames come from the language fusion when the model has one, since it follows the encoder in a stream.
    """

    def __init__(self, model) -> None:
        fusion = getattr(model, "language_fusion", None)
        self.from_fusion = fusion is not None
        self.chunks: list[torch.Tensor] = []
        self.handle = (fusion if self.from_fusion else model.encoder).register_forward_hook(self._record)

    def take(self) -> np.ndarray:
        """The recorded frames, after which recording stops."""
        self.handle.remove()

        return torch.cat(self.chunks, dim=-1)[0].float().numpy()

    def _record(self, module, inputs, output) -> None:
        self.chunks.append(output if self.from_fusion else output[0])


def _heads(model, single_head_style: str) -> list[tuple[str, object, object]]:
    if hasattr(model, "heads"):
        return [(STYLE_BY_HEAD[name], model.heads[name], model.decodings[name]) for name in model.heads]
    return [(single_head_style, model.head, model.decoding)]


def _is_varied(expected: dict) -> bool:
    """Whether every head writes several words from several tokens on the speech clips, at a natural rate.

    A transducer that emits many tokens per frame runs into the symbol limit on every frame, and its many decisions
    narrow the margin.
    """
    for name, recording in expected["recordings"].items():
        for head in recording["heads"].values():
            if len(head["tokens"]) > MAX_TOKENS_PER_FRAME * recording["encoded_length"]:
                return False
            if name in SPEECH_CLIPS_FOR_VARIETY and (
                len(head["words"]) < MIN_WORDS or len(set(head["tokens"])) < MIN_DISTINCT_TOKENS
            ):
                return False
    return True


def _decisions(prefix: str, logits: torch.Tensor) -> dict[str, np.ndarray]:
    """The best classes of every decision and their logits, best first.

    Full rows of a 1025-class vocabulary would take megabytes. The best classes are enough to check the decisions:
    the Swift tests compare these logits and require every other class to stay below the last of them.
    """
    best = logits.reshape(-1, logits.shape[-1]).topk(min(DECISION_CLASSES, logits.shape[-1]), dim=-1)
    return {f"{prefix}.logits": best.values.numpy(), f"{prefix}.classes": best.indices.int().numpy()}


def word_entry(word) -> dict:
    return {"text": word.text, "start": round(word.start, TIME_DIGITS), "end": round(word.end, TIME_DIGITS)}


def segment_entry(segment) -> dict:
    return {
        "text": segment.text,
        "start": round(segment.start, TIME_DIGITS),
        "end": round(segment.end, TIME_DIGITS),
        "words": [word_entry(word) for word in segment.words],
    }


def _save(tensors: dict[str, np.ndarray], path: Path) -> None:
    """Writes arrays in C order: safetensors copies the buffer as it is, and PyTorch often returns transposed views."""
    save_file({name: np.ascontiguousarray(array) for name, array in tensors.items()}, str(path))


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


SEGMENTATION_STEP_SECONDS: Final = 0.04
SEGMENTATION_SEED: Final = 7
SILENCE_PROBABILITY_SPREAD: Final = 0.15
SPEECH_PROBABILITIES: Final = (0.6, 1.0)
UNDECIDED_PROBABILITIES: Final = (0.36, 0.49)


def _fill(probabilities: np.ndarray, generator, start: float, end: float, bounds: tuple[float, float]) -> None:
    """Draws the probabilities of the steps from `start` to `end` seconds uniformly between two bounds."""
    first, last = round(start / SEGMENTATION_STEP_SECONDS), round(end / SEGMENTATION_STEP_SECONDS)
    low, high = bounds
    probabilities[first:last] = low + (high - low) * generator.random(last - first)


class SegmentationCase:
    """Speech probabilities on the VAD's 40 ms grid and the segment boundaries the reference plans from them."""

    def __init__(
        self,
        name: str,
        speech: list[tuple[float, float]],
        duration: float,
        settings: dict,
        undecided: list[tuple[float, float]] | None = None,
    ) -> None:
        """Probabilities are below `neg_threshold` outside speech, above `threshold` in it, and between the two in
        the `undecided` intervals."""
        self.name = name
        self.duration = duration
        self.settings = settings
        steps = round(duration / SEGMENTATION_STEP_SECONDS)
        generator = np.random.default_rng(SEGMENTATION_SEED)
        probabilities = SILENCE_PROBABILITY_SPREAD * generator.random(steps)
        for start, end in speech:
            _fill(probabilities, generator, start, end, SPEECH_PROBABILITIES)
        for start, end in undecided or []:
            _fill(probabilities, generator, start, end, UNDECIDED_PROBABILITIES)
        self.probabilities = probabilities.astype(np.float32)

    def run(self) -> dict:
        with tempfile.TemporaryDirectory() as scratch:
            silence = Path(scratch) / "silence.wav"
            soundfile.write(str(silence), np.zeros(round(self.duration * SAMPLE_RATE), np.int16), SAMPLE_RATE)
            _, boundaries = segment_audio_file(
                str(silence), SAMPLE_RATE, vad=self.speech_probabilities, **self.settings
            )
        return {
            "name": self.name,
            "duration": self.duration,
            "settings": self.settings,
            "probabilities": [round(float(value), TIME_DIGITS) for value in self.probabilities],
            "boundaries": [[round(start, TIME_DIGITS), round(end, TIME_DIGITS)] for start, end in boundaries],
        }

    def speech_probabilities(self, audio) -> np.ndarray:
        """The case's probabilities, whatever the audio, in place of the reference VAD."""
        return self.probabilities


LONG_FORM_CASE: Final = SegmentationCase(
    "long-form", [(0.6, 5.5), (5.9, 9.8), (11.0, 16.5), (17.2, 24.6)], 25.0, {"strict_limit_duration": 8.0}
)

SEGMENTATION_CASES: Final = (
    SegmentationCase("pauses-merge-and-split", [(1.0, 3.0), (3.5, 6.0), (8.0, 9.0)], 10.0, {}),
    SegmentationCase("speech-at-both-edges", [(0.0, 2.0), (7.5, 10.0)], 10.0, {}),
    SegmentationCase("no-speech", [], 5.0, {}),
    SegmentationCase("continuous-speech-longer-than-limit", [(0.5, 74.0)], 75.0, {}),
    SegmentationCase(
        "close-pieces-longer-than-limit",
        [(start, start + 4.5) for start in np.arange(0.0, 70.0, 5.0).tolist()],
        72.0,
        {},
    ),
    SegmentationCase(
        "custom-limit-and-pause",
        [(start, start + 4.0) for start in np.arange(0.0, 40.0, 4.5).tolist()],
        42.0,
        {"strict_limit_duration": 20.0, "merge_gap": 0.3},
    ),
    SegmentationCase(
        "undecided-probabilities-extend-speech-only",
        [(1.0, 2.0)],
        6.0,
        {},
        undecided=[(2.0, 3.0), (4.0, 5.0)],
    ),
    SegmentationCase(
        "shortest-speech-and-pauses",
        [(1.0, 1.04), (2.0, 2.08), (3.0, 3.12), (4.0, 5.0), (5.04, 6.0), (7.0, 8.0), (8.12, 9.0)],
        10.0,
        {"merge_gap": 0.0, "pad": 0.0},
    ),
    SegmentationCase(
        "pause-longer-than-limit",
        [(1.0, 1.5), (2.0, 2.4), (4.0, 4.4)],
        5.5,
        {"strict_limit_duration": 1.0, "merge_gap": 1.03},
    ),
)


BOUNDARY_TOLERANCE_SECONDS: Final = 1e-6
LOGIT_DRIFT_SHARE: Final = 0.5
DECISION_TOLERANCE_CAP: Final = 1e-3  # Tolerance.decisionLogits in the Swift tests


def _shared_class_drift(computed: dict[str, np.ndarray], committed: dict[str, np.ndarray], prefix: str) -> float:
    """The largest logit difference of a class stored for the same decision in both sets.

    Classes below the best can swap ranks within the stored eight, or leave them, without changing a decision.
    """
    computed_classes = computed[f"{prefix}.classes"]
    committed_classes = committed[f"{prefix}.classes"]
    shared = computed_classes[:, :, None] == committed_classes[:, None, :]
    differences = np.abs(computed[f"{prefix}.logits"][:, :, None] - committed[f"{prefix}.logits"][:, None, :])
    return float(differences[shared].max())


class FixtureComparison:
    """How generated fixtures differ from the committed ones, and how this platform's reference drifts on them.

    Generated and committed fixtures must decode to identical tokens, frames, text and words, and give segment
    boundaries within a microsecond. Their weights differ slightly, because random initialisation and calibration
    depend on the platform, so their logits are not compared. Instead the reference runs the committed weights on
    this platform: its decision logits must stay within half the tolerance the Swift tests allow, or too little of
    that tolerance is left for MLX.
    """

    def __init__(self, generated: Path, committed: Path) -> None:
        self.generated = generated
        self.committed = committed
        self.writer = FixtureWriter(committed)
        self.report: list[str] = []
        self.differences: list[str] = []

    def run(self) -> None:
        torch.set_grad_enabled(False)
        for spec in TINY_MODELS:
            self._compare_tiny_model(spec.identifier)
            self._measure_drift(spec)
        self._compare_segmentation()

    def _compare_tiny_model(self, identifier: str) -> None:
        new_directory, old_directory = (root / "tiny" / identifier for root in (self.generated, self.committed))
        new, old = _read_json(new_directory / "expected.json"), _read_json(old_directory / "expected.json")
        self._compare_decoded(identifier, _decoded_results(new), _decoded_results(old))
        new_arrays = load_file(str(new_directory / "expected.safetensors"))
        old_arrays = load_file(str(old_directory / "expected.safetensors"))
        if new_arrays.keys() != old_arrays.keys():
            self.differences.append(f"{identifier}: the arrays differ: {sorted(new_arrays.keys() ^ old_arrays.keys())}")

    def _measure_drift(self, spec) -> None:
        """Runs the reference on the committed weights of a tiny model and compares its decisions with the recorded.

        The heads run on the committed encoder outputs, as in the Swift tests, and their decision logits must stay
        within the budget; streamed frames are decoded chunk by chunk, as a stream decodes them. From audio the
        logits drift more, through the log-mel rounding in quiet bands; that drift is only reported, since the Swift
        tests compare decoded results from audio.
        """
        directory = self.committed / "tiny" / spec.identifier
        expected = _read_json(directory / "expected.json")
        committed = load_file(str(directory / "expected.safetensors"))
        model = spec.build(spec.seed, self.writer.calibration())
        load_mlx_weights(model, directory / "model" / WEIGHTS_NAME)
        recorder = DecisionRecorder(model)
        from_audio, _ = self.writer.capture(model, spec.single_head_style, recorder)
        from_encoded = {}

        prefixes = [""] + [f"{tag}." for tag in expected.get("hints", {})]

        for prefix in prefixes:
            for clip in TINY_MODEL_CLIPS:
                encoded = torch.from_numpy(committed[f"{prefix}{clip}.encoded"])[None]
                length = torch.tensor([encoded.shape[-1]])

                for style, head, decoding in _heads(model, spec.single_head_style):
                    decoding.decode(head, encoded, length)
                    from_encoded |= _decisions(f"{prefix}{clip}.{style}", recorder.take(head))

        for lookahead in expected.get("streaming", {}):
            encoded = torch.from_numpy(committed[f"streaming.{lookahead}.encoded"])[None]
            chunk = round(int(lookahead) / model.encoder.frame_shift_ms)

            for style, head, decoding in _heads(model, spec.single_head_style):
                state = DecoderStreamState()

                for start in range(0, encoded.shape[-1], chunk):
                    decode_frames(head, decoding, encoded[..., start : start + chunk], state)

                from_encoded |= _decisions(f"streaming.{lookahead}.{style}", recorder.take(head))

        recorder.close()

        budget = LOGIT_DRIFT_SHARE * min(DECISION_TOLERANCE_CAP, expected["decision_margin"] / 2)
        drift = 0.0
        for name in sorted(from_encoded):
            if not name.endswith(".classes") or not committed[name].size:
                continue
            if not np.array_equal(from_encoded[name][:, 0], committed[name][:, 0]):
                self.differences.append(f"{spec.identifier} {name}: the decisions differ on the committed weights")
            else:
                drift = max(drift, _shared_class_drift(from_encoded, committed, name.removesuffix(".classes")))
        audio_drift = 0.0
        for name in sorted(from_audio):
            if not name.endswith(".classes") or not committed[name].size:
                continue
            if from_audio[name].shape != committed[name].shape:
                self.report.append(
                    f"{spec.identifier} {name}: {from_audio[name].shape} decisions from audio, "
                    f"{committed[name].shape} committed"
                )
            else:
                audio_drift = max(
                    audio_drift, _shared_class_drift(from_audio, committed, name.removesuffix(".classes"))
                )
        share = f"{drift / budget:.0%} of the allowed {budget:.2e}"
        self.report.append(
            f"{spec.identifier}: decision logits drift {drift:.2e} on the committed weights, {share}; "
            f"{audio_drift:.2e} from audio"
        )
        if drift > budget:
            self.differences.append(f"{spec.identifier}: logits drift {drift:.2e} exceeds {budget:.2e}")

    def _compare_decoded(self, identifier: str, new: dict[str, tuple], old: dict[str, tuple]) -> None:
        for key in sorted(new.keys() | old.keys()):
            if key not in new or key not in old:
                self.differences.append(f"{identifier} {key}: present in only one fixture set")
            elif new[key] != old[key]:
                self.differences.append(f"{identifier} {key}: decoded results differ")

    def _compare_segmentation(self) -> None:
        new, old = (_read_json(root / "segmentation.json") for root in (self.generated, self.committed))
        if [case["name"] for case in new["cases"]] != [case["name"] for case in old["cases"]]:
            self.differences.append("segmentation: the cases differ")
            return
        for new_case, old_case in zip(new["cases"], old["cases"], strict=True):
            new_edges = np.array(new_case["boundaries"]).ravel()
            old_edges = np.array(old_case["boundaries"]).ravel()
            if new_edges.shape != old_edges.shape or not np.allclose(
                new_edges, old_edges, atol=BOUNDARY_TOLERANCE_SECONDS
            ):
                self.differences.append(f"segmentation {new_case['name']}: boundaries differ")


def _decoded_results(expected: dict) -> dict[str, tuple]:
    """The tokens, frames, text and words of every head, offline by clip and hint and streaming by lookahead."""
    results = {}
    for clip, recording in expected["recordings"].items():
        for style, head in recording["heads"].items():
            results[f"{clip} {style}"] = (head["tokens"], head["frames"], head["text"], head["words"])

    for tag, recordings in expected.get("hints", {}).items():
        for clip, recording in recordings.items():
            for style, head in recording["heads"].items():
                results[f"{tag} {clip} {style}"] = (head["tokens"], head["frames"], head["text"], head["words"])

    for style, segments in expected["long_form"].items():
        results[f"long-form {style}"] = segments
    for lookahead, stream in expected.get("streaming", {}).items():
        for style, head in stream["heads"].items():
            results[f"streaming {lookahead} ms {style}"] = (head["tokens"], head["frames"], head["packets"])
    return results


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["clips", "seeds", "tiny", "compare", "configurations"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    if arguments.command == "clips":
        audio = arguments.output / "audio"
        audio.mkdir(parents=True, exist_ok=True)
        for clip in SPEECH_CLIPS:
            clip.cut(audio)
    elif arguments.command == "seeds":
        torch.set_grad_enabled(False)
        writer = FixtureWriter(arguments.output)
        for spec in TINY_MODELS:
            seed, margin, varied = writer.search_seed(spec)
            print(f"{spec.identifier}: seed {seed}, margin {margin:.2e}, {varied} varied seeds")
    elif arguments.command == "compare":
        comparison = FixtureComparison(arguments.output, DEFAULT_OUTPUT)
        comparison.run()
        print("\n".join(comparison.report))
        print("\n".join(comparison.differences) or "The committed fixtures match the generated ones.")
        raise SystemExit(1 if comparison.differences else 0)
    elif arguments.command == "configurations":
        ReferenceConfigurations().write()
    else:
        FixtureWriter(arguments.output).write_all()
