import pytest

from gigaam_tools.fixtures import DEFAULT_OUTPUT, LONG_FORM_CASE, VAD_CLIP
from gigaam_tools.longform import EndedLongForm, LibraryLongForm, SpeechEnds
from gigaam_tools.tiny import TINY_MODELS

CLIP = DEFAULT_OUTPUT / "audio" / f"{VAD_CLIP}.wav"


def test_segments_end_at_their_last_speech():
    speech = [(1.0, 2.0), (2.5, 3.0), (6.0, 9.0)]
    boundaries = [(0.8, 3.2), (5.8, 7.5), (7.5, 9.2)]

    assert SpeechEnds(speech).apply(boundaries) == [(0.8, 3.0), (5.8, 7.5), (7.5, 9.0)]


def test_a_segment_without_speech_keeps_its_end():
    assert SpeechEnds([(1.0, 2.0)]).apply([(3.0, 4.0)]) == [(3.0, 4.0)]


@pytest.mark.skipif(not CLIP.exists(), reason="needs the fetched fixtures")
@pytest.mark.parametrize("spec", TINY_MODELS, ids=str)
def test_without_padding_the_long_form_is_the_reference_one(spec, calibration):
    """Unpadded segments that are never split already end at speech, so nothing changes."""
    model = spec.build(seed=spec.seed, calibration=calibration)
    settings = {"pad": 0.0}
    vad = LONG_FORM_CASE.speech_probabilities
    reference = model.transcribe_longform(str(CLIP), word_timestamps=True, fr_batch_size=1, vad=vad, **settings)
    ended = EndedLongForm(model, settings, vad=vad).transcribe(CLIP, word_timestamps=True)
    reference_heads = reference if isinstance(reference, dict) else {"": reference}
    ended_heads = ended if isinstance(ended, dict) else {"": ended}

    for name, result in reference_heads.items():
        assert ended_heads[name].segments == result.segments


@pytest.mark.parametrize("spec", TINY_MODELS, ids=str)
def test_only_the_multilingual_model_ends_segments_at_speech(spec, calibration):
    model = spec.build(seed=spec.seed, calibration=calibration)

    assert LibraryLongForm(model, {}).ends_at_speech == ("multilingual" in spec.identifier)
