import json
import shutil

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file, save_file

from gigaam_tools.convert import CATALOG, sha256
from gigaam_tools.fixtures import (
    DEFAULT_OUTPUT,
    SEGMENTATION_CASES,
    SEGMENTATION_STEP_SECONDS,
    FixtureComparison,
    FixtureWriter,
    SegmentationCase,
    _decisions,
)
from gigaam_tools.tiny import (
    BLANK_SHARE,
    EXACT_BUFFERS,
    FEATURE_BUFFERS,
    ROUNDED_BUFFERS,
    TINY_MODELS,
    TOKENIZERS,
    DecisionRecorder,
    feature_extractor,
    word_starts,
)

SHARE_TOLERANCE = 0.05
MAX_SYMBOLS_PER_FRAME = 10

LIMIT_TOLERANCE_SECONDS = 1e-6


def test_segmentation_case_marks_speech_steps():
    case = SegmentationCase("one-word", [(1.0, 2.0)], 3.0, {})
    speech = np.zeros(case.probabilities.size, bool)
    speech[25:50] = True

    assert case.probabilities.size == round(3.0 / SEGMENTATION_STEP_SECONDS)
    assert case.probabilities.dtype == np.float32
    assert (case.probabilities[speech] >= 0.6).all()
    assert (case.probabilities[~speech] < 0.15).all()


@pytest.mark.parametrize("case", SEGMENTATION_CASES, ids=[case.name for case in SEGMENTATION_CASES])
def test_segmentation_cases_plan_ordered_segments_within_the_limit(case):
    result = case.run()
    limit = case.settings.get("strict_limit_duration", 30.0)
    edges = [edge for boundary in result["boundaries"] for edge in boundary]

    assert edges == sorted(edges)
    assert all(0.0 <= edge <= case.duration for edge in edges)
    assert all(end - start <= limit + LIMIT_TOLERANCE_SECONDS for start, end in result["boundaries"])
    assert len(result["probabilities"]) == case.probabilities.size


def test_segmentation_without_speech_has_no_segments():
    no_speech = next(case for case in SEGMENTATION_CASES if case.name == "no-speech")

    assert no_speech.run()["boundaries"] == []


def test_calibration_sets_how_often_blank_and_word_starts_win(calibration):
    spec = next(spec for spec in TINY_MODELS if spec.encoder == "conformer" and spec.decoder == "ctc")
    model = spec.build(seed=1, calibration=calibration)
    winners = []

    with torch.no_grad():
        for waveform in calibration:
            encoded, _ = model.forward(waveform[None], torch.tensor([waveform.numel()]))
            winners.append(model.head(encoder_output=encoded)[0].argmax(-1))

    winners = torch.cat(winners)
    blank = model.head.decoder_layers[0].out_channels - 1

    assert abs(float((winners == blank).float().mean()) - BLANK_SHARE) < SHARE_TOLERANCE
    assert torch.isin(winners, torch.tensor(word_starts(model.decoding.tokenizer))).any()
    assert len(set(winners.tolist())) > 5


@pytest.mark.parametrize("decoder", ["ctc", "rnnt"])
def test_decision_recorder_keeps_one_row_per_greedy_decision(calibration, decoder):
    spec = next(spec for spec in TINY_MODELS if spec.encoder == "conformer" and spec.decoder == decoder)
    model = spec.build(seed=1, calibration=calibration)
    recorder = DecisionRecorder(model)
    samples = torch.randn(1, 16_000, generator=torch.Generator().manual_seed(1))

    with torch.no_grad():
        encoded, encoded_length = model.forward(samples, torch.tensor([samples.shape[-1]]))
        _, tokens, _ = model.decoding.decode(model.head, encoded, encoded_length)[0]

    logits = recorder.take(model.head)
    recorder.close()

    with torch.no_grad():
        model.decoding.decode(model.head, encoded, encoded_length)

    choices = logits.argmax(-1).tolist()
    blank = logits.shape[1] - 1
    top = logits.topk(2, dim=-1).values
    frames = int(encoded_length[0])
    assert recorder.take(model.head).shape[0] == 0
    assert recorder.smallest == float((top[:, 0] - top[:, 1]).min())

    if decoder == "ctc":
        assert len(choices) == frames
    else:
        assert [choice for choice in choices if choice != blank] == tokens
        assert frames - len(tokens) // MAX_SYMBOLS_PER_FRAME <= choices.count(blank) <= frames


def test_feature_fixtures_hold_the_reference_features(tmp_path):
    shutil.copytree(DEFAULT_OUTPUT / "audio", tmp_path / "audio")
    writer = FixtureWriter(tmp_path)
    writer.write_features()
    written = load_file(str(tmp_path / "features.safetensors"))

    clips = [key.removesuffix(".audio") for key in written if key.endswith(".audio")]

    for buffers in FEATURE_BUFFERS:
        extractor = feature_extractor(buffers)
        np.testing.assert_array_equal(written[f"{buffers}.window"], extractor.featurizer[0].spectrogram.window.numpy())
        np.testing.assert_array_equal(written[f"{buffers}.filters"], extractor.featurizer[0].mel_scale.fb.numpy())

        for name in clips:
            samples = written[f"{name}.audio"]
            features, _ = extractor(torch.from_numpy(samples)[None], torch.tensor([samples.size]))
            np.testing.assert_array_equal(written[f"{buffers}.{name}.features"], features[0].numpy(), err_msg=name)


def test_rounded_buffers_are_bfloat16_values_of_the_exact_ones():
    exact = feature_extractor(EXACT_BUFFERS).featurizer[0]
    rounded = feature_extractor(ROUNDED_BUFFERS).featurizer[0]

    for name in ("spectrogram.window", "mel_scale.fb"):
        exact_buffer, rounded_buffer = exact.get_buffer(name), rounded.get_buffer(name)
        assert torch.equal(rounded_buffer, exact_buffer.bfloat16().float()), name
        assert not torch.equal(rounded_buffer, exact_buffer), name


@pytest.mark.parametrize("spec", TINY_MODELS, ids=[spec.identifier for spec in TINY_MODELS])
def test_tiny_models_compute_features_with_their_buffers(spec, calibration):
    model = spec.build(seed=1, calibration=calibration)
    expected = feature_extractor(spec.feature_buffers).featurizer[0]

    for name, buffer in model.preprocessor.featurizer[0].named_buffers():
        assert torch.equal(buffer, expected.get_buffer(name)), name


def test_compare_finds_a_changed_token(tmp_path):
    shutil.copytree(DEFAULT_OUTPUT, tmp_path, dirs_exist_ok=True)
    path = tmp_path / "tiny" / TINY_MODELS[0].identifier / "expected.json"
    expected = json.loads(path.read_text(encoding="utf-8"))
    style, head = next(iter(expected["recordings"]["ru-short"]["heads"].items()))
    head["tokens"][0] += 1
    del expected["recordings"]["tone"]
    path.write_text(json.dumps(expected), encoding="utf-8")

    assert _differences(DEFAULT_OUTPUT) == []
    assert _differences(tmp_path) == [
        f"{TINY_MODELS[0].identifier} ru-short {style}: decoded results differ",
        f"{TINY_MODELS[0].identifier} tone {style}: present in only one fixture set",
    ]


def test_compare_measures_drift_against_the_committed_logits(tmp_path):
    shutil.copytree(DEFAULT_OUTPUT, tmp_path, dirs_exist_ok=True)
    spec = TINY_MODELS[0]
    directory = tmp_path / "tiny" / spec.identifier
    margin = json.loads((directory / "expected.json").read_text(encoding="utf-8"))["decision_margin"]
    arrays = load_file(str(directory / "expected.safetensors"))
    name = next(name for name in arrays if name.endswith(".logits"))
    arrays[name] = arrays[name] + margin
    save_file(arrays, str(directory / "expected.safetensors"))

    comparison = FixtureComparison(tmp_path, tmp_path)
    comparison.run()

    [difference] = comparison.differences
    label, _, drift = difference.split(" exceeds")[0].rpartition(" ")
    assert label == f"{spec.identifier}: logits drift"
    assert float(drift) == pytest.approx(margin, rel=1e-2)


def test_compare_measures_streaming_drift_on_the_committed_frames(tmp_path):
    shutil.copytree(DEFAULT_OUTPUT, tmp_path, dirs_exist_ok=True)
    spec = next(spec for spec in TINY_MODELS if spec.encoder == "zapformer")
    directory = tmp_path / "tiny" / spec.identifier
    margin = json.loads((directory / "expected.json").read_text(encoding="utf-8"))["decision_margin"]
    arrays = load_file(str(directory / "expected.safetensors"))
    name = next(name for name in arrays if name.startswith("streaming.") and name.endswith(".logits"))
    arrays[name] = arrays[name] + margin
    save_file(arrays, str(directory / "expected.safetensors"))

    comparison = FixtureComparison(tmp_path, tmp_path)
    comparison.run()

    [difference] = comparison.differences
    assert difference.startswith(f"{spec.identifier}: logits drift")


def test_compare_ignores_lower_classes_that_swap_ranks(tmp_path):
    shutil.copytree(DEFAULT_OUTPUT, tmp_path, dirs_exist_ok=True)
    path = tmp_path / "tiny" / TINY_MODELS[0].identifier / "expected.safetensors"
    arrays = load_file(str(path))
    name = next(name for name in arrays if name.endswith(".classes"))
    prefix = name.removesuffix(".classes")

    for suffix in (".classes", ".logits"):
        array = arrays[prefix + suffix].copy()
        array[:, [-2, -1]] = array[:, [-1, -2]]
        arrays[prefix + suffix] = array

    save_file(arrays, str(path))

    comparison = FixtureComparison(tmp_path, tmp_path)
    comparison.run()

    assert comparison.differences == []


def _differences(generated) -> list[str]:
    comparison = FixtureComparison(generated, DEFAULT_OUTPUT)
    comparison.run()

    return comparison.differences


def test_decisions_keep_the_best_classes_best_first():
    logits = torch.tensor([[0.0, 3.0, 1.0, 2.0] + [-1.0 - index / 10 for index in range(10)]])
    decisions = _decisions("clip.raw", logits)

    assert decisions["clip.raw.classes"].tolist() == [[1, 3, 2, 0, 4, 5, 6, 7]]
    assert decisions["clip.raw.logits"][0, :4].tolist() == [3.0, 2.0, 1.0, 0.0]


def test_tokenizers_are_the_pinned_reference_files():
    pins = {name: digest for entry in CATALOG for name, digest in entry.checkpoint.digests.items()}
    tokenizers = sorted(TOKENIZERS.glob("*.model"))

    assert tokenizers
    assert {path.name: sha256(path) for path in tokenizers} == {path.name: pins.get(path.name) for path in tokenizers}
