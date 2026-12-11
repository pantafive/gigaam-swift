"""The audio clips that fixtures are computed on."""

import hashlib
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import soundfile

SAMPLE_RATE: Final = 16_000
DOWNLOAD_TIMEOUT_SECONDS: Final = 600
SYNTHETIC_SEED: Final = 20_261_211
CLICK_SAMPLES: Final = 480  # 30 ms: one encoder frame, which spans 40 ms


@dataclass(frozen=True, slots=True)
class SpeechClip:
    """An excerpt of a public-domain LibriVox recording."""

    name: str
    url: str
    sha256: str
    start_seconds: float
    duration_seconds: float

    def cut(self, directory: Path) -> Path:
        """Downloads the recording, verifies it and writes the excerpt as 16 kHz mono 16-bit WAV."""
        target = directory / f"{self.name}.wav"
        with tempfile.TemporaryDirectory() as scratch:
            source = Path(scratch) / "source.mp3"
            with urllib.request.urlopen(self.url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
                source.write_bytes(response.read())
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest != self.sha256:
                raise ValueError(f"{self.url} has SHA-256 {digest}, expected {self.sha256}")

            command = [
                "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                "-ss", str(self.start_seconds), "-t", str(self.duration_seconds), "-i", str(source),
                "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-map_metadata", "-1", str(target),
            ]  # fmt: skip
            subprocess.run(command, check=True)
        return target


RUSSIAN_FAIRY_TALES: Final = (
    "https://archive.org/download/russianfairytales2_2103_librivox/russianfairytales2_01_afanasyev_64kb.mp3"
)
RUSSIAN_FAIRY_TALES_SHA256: Final = "0a545f8d5e4b95f7fed7a7510f2f9822db551e0a26635f7d74a7dea1e3fccaff"
BLACK_MONK: Final = "https://archive.org/download/blackmonk_2007_librivox/blackmonk_01_chekhov_64kb.mp3"
BLACK_MONK_SHA256: Final = "6db00364528c1f9e08659a9f5190d1684da86347fbe56f3dbf3e11898771caf1"

SPEECH_CLIPS: Final = (
    SpeechClip("ru-short", RUSSIAN_FAIRY_TALES, RUSSIAN_FAIRY_TALES_SHA256, 28.9, 6.0),
    SpeechClip("en-short", BLACK_MONK, BLACK_MONK_SHA256, 130.3, 6.0),
    SpeechClip("ru-long", RUSSIAN_FAIRY_TALES, RUSSIAN_FAIRY_TALES_SHA256, 52.0, 25.0),
)


def read_wav(path: Path) -> np.ndarray:
    samples, rate = soundfile.read(str(path), dtype="float32")
    if rate != SAMPLE_RATE or samples.ndim != 1:
        raise ValueError(f"{path} is not 16 kHz mono")
    return samples


def synthetic_clips() -> dict[str, np.ndarray]:
    """Deterministic signals that cover edge cases of feature extraction."""
    generator = np.random.default_rng(SYNTHETIC_SEED)
    time = np.arange(int(1.5 * SAMPLE_RATE)) / SAMPLE_RATE
    tone = 0.3 * np.sin(2 * np.pi * 220 * time) + 0.2 * np.sin(2 * np.pi * 3_000 * time)
    chirp_time = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    chirp = 0.5 * np.sin(2 * np.pi * (50 * chirp_time + (7_900 - 50) / 4 * chirp_time**2))
    clips = {
        "tone": tone + 0.01 * generator.standard_normal(time.size),
        "chirp": chirp,
        "noise": 0.1 * generator.standard_normal(SAMPLE_RATE),
        "silence": np.zeros(SAMPLE_RATE),
        "click": 0.3 * generator.standard_normal(CLICK_SAMPLES),
    }
    return {name: samples.astype(np.float32) for name, samples in clips.items()}
