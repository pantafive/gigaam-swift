import io
from unittest import mock

import numpy as np
import pytest
import soundfile

from gigaam_tools.clips import SAMPLE_RATE, SpeechClip, read_wav, synthetic_clips


def test_synthetic_clips_are_deterministic_float32():
    first, second = synthetic_clips(), synthetic_clips()

    assert first.keys() == second.keys()
    for name, samples in first.items():
        assert samples.dtype == np.float32, name
        np.testing.assert_array_equal(samples, second[name], err_msg=name)


def test_cut_rejects_a_changed_recording(tmp_path):
    clip = SpeechClip("changed", "https://example.invalid/changed.mp3", "0" * 64, 0.0, 1.0)
    download = io.BytesIO(b"not the recording")

    with mock.patch("urllib.request.urlopen", return_value=download), pytest.raises(ValueError, match="SHA-256"):
        clip.cut(tmp_path)
    assert not (tmp_path / "changed.wav").exists()


def test_read_wav_returns_mono_float32(tmp_path):
    path = tmp_path / "mono.wav"
    soundfile.write(str(path), np.full(160, 0.5, np.float32), SAMPLE_RATE, subtype="PCM_16")

    samples = read_wav(path)

    assert samples.dtype == np.float32
    np.testing.assert_allclose(samples, 0.5, atol=1 / 32_768)


@pytest.mark.parametrize(("channels", "rate"), [(2, SAMPLE_RATE), (1, 8_000)])
def test_read_wav_rejects_other_formats(tmp_path, channels, rate):
    path = tmp_path / "other.wav"
    soundfile.write(str(path), np.zeros((160, channels), np.float32), rate)

    with pytest.raises(ValueError, match="16 kHz mono"):
        read_wav(path)
