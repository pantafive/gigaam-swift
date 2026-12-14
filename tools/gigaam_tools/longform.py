"""The reference long form as the library recognizes it.

The reference `transcribe_longform` keeps the padding of every segment after its speech too, and GigaAM Multilingual
cuts the last word before that trailing silence. For that model the library ends each segment at the end of the last
speech that starts in it, as `SpeechEnds` computes from the reference boundaries and speech intervals, and recognizes
the segments one per batch as `transcribe_longform` does.
"""

from pathlib import Path
from typing import Final

import numpy as np
import torch
from gigaam.preprocess import load_audio
from gigaam.types import LongformTranscriptionResult, Segment, Word
from gigaam.utils import AudioDataset
from gigaam.vad_utils import get_vad_model, segment_audio_file, speech_timestamps
from torch.utils.data import DataLoader

from .clips import SAMPLE_RATE

# The step of the speech probabilities that a `vad` callable returns, as `segment_audio_file` assumes.
CALLABLE_VAD_STEP: Final = 0.04
VAD_BATCH_SIZE: Final = 32
# The settings of `segment_audio_file` that `speech_timestamps` takes as well.
SPEECH_SETTINGS: Final = ("threshold", "neg_threshold", "min_speech_duration", "min_silence_duration")
WORD_TIME_DIGITS: Final = 3


class SpeechEnds:
    """Ends every segment at the end of the last speech that starts in it.

    A segment that ends inside speech, where an over-long stretch is cut, keeps its end.
    """

    def __init__(self, speech: list[tuple[float, float]]) -> None:
        self.speech = speech

    def apply(self, boundaries: list[tuple[float, float]]) -> list[tuple[float, float]]:
        ended = []

        for start, end in boundaries:
            stops = [stop for begin, stop in self.speech if begin < end]
            last = stops[-1] if stops else end
            ended.append((start, min(end, last) if last > start else end))

        return ended


class EndedLongForm:
    """The reference long form of one model with the segment ends of `SpeechEnds`.

    `settings` are those of `segment_audio_file`; `vad`, when given, replaces the detector as there.
    """

    def __init__(self, model, settings: dict, vad=None) -> None:
        self.model = model
        self.settings = settings
        self.vad = vad

    def boundaries(self, path: Path) -> list[tuple[float, float]]:
        _, boundaries = segment_audio_file(
            str(path), SAMPLE_RATE, device=self.model._device, vad=self.vad, **self.settings
        )
        audio = load_audio(str(path))

        if self.vad is None:
            detector = get_vad_model(self.model._device)
            probabilities = detector.speech_probs(audio, batch_size=VAD_BATCH_SIZE).numpy()
            step = detector.step_sec
        else:
            probabilities = np.asarray(self.vad(audio))
            step = CALLABLE_VAD_STEP

        speech_settings = {name: self.settings[name] for name in SPEECH_SETTINGS if name in self.settings}
        speech = speech_timestamps(probabilities, step, audio.shape[0] / SAMPLE_RATE, **speech_settings)

        return SpeechEnds(speech).apply(boundaries)

    @torch.inference_mode()
    def transcribe(self, path: Path, word_timestamps: bool):
        """What `transcribe_longform` returns, by head for a model with several, for the ended segments."""
        audio = load_audio(str(path))
        boundaries = self.boundaries(path)
        segments = [audio[round(start * SAMPLE_RATE) : round(end * SAMPLE_RATE)] for start, end in boundaries]
        heads = self.model.heads if hasattr(self.model, "heads") else {"": None}
        results: dict[str, list[Segment]] = {name: [] for name in heads}

        if segments:
            loader = DataLoader(AudioDataset(segments, tokenizer=None), batch_size=1, collate_fn=AudioDataset.collate)

            for index, (samples, lengths) in enumerate(loader):
                self._recognize(samples, lengths, boundaries[index], word_timestamps, results)

        ended = {name: LongformTranscriptionResult(segments=items) for name, items in results.items()}

        return ended.get("", ended)

    def _recognize(self, samples, lengths, boundary, word_timestamps: bool, results: dict) -> None:
        samples = samples.to(device=self.model._device, dtype=torch.float32)
        lengths = lengths.to(self.model._device)
        encoded, encoded_lengths = self.model.forward(samples, lengths, None)
        decoded = self.model._decode(encoded, encoded_lengths, lengths, word_timestamps)
        by_head = decoded if isinstance(decoded, dict) else {"": decoded}
        start, end = boundary

        for name, items in by_head.items():
            text, words = items[0]
            timed = None

            if word_timestamps:
                timed = [
                    Word(
                        text=word.text,
                        start=round(word.start + start, WORD_TIME_DIGITS),
                        end=round(word.end + start, WORD_TIME_DIGITS),
                    )
                    for word in words or []
                ]

            results[name].append(Segment(text=text, start=start, end=end, words=timed))


class LibraryLongForm:
    """The long form that the library recognizes with one model.

    GigaAM Multilingual, the model with language conditioning, gets the segment ends of `EndedLongForm`; the other
    models keep the segments of the reference `transcribe_longform`. Both recognize one segment per batch.
    """

    def __init__(self, model, settings: dict, vad=None) -> None:
        self.model = model
        self.settings = settings
        self.vad = vad

    @property
    def ends_at_speech(self) -> bool:
        return getattr(self.model, "language_embedding", None) is not None

    def transcribe(self, path: Path, word_timestamps: bool):
        if self.ends_at_speech:
            return EndedLongForm(self.model, self.settings, vad=self.vad).transcribe(path, word_timestamps)

        return self.model.transcribe_longform(
            str(path), word_timestamps=word_timestamps, fr_batch_size=1, vad=self.vad, **self.settings
        )
