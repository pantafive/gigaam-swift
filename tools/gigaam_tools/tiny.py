"""Reference models with the real architectures, tiny sizes and random weights.

Their outputs exercise every code path of the Swift port at a fraction of the size of the real models. Every
parameter moves off its initial value, so a port that ignored a norm weight or a scale would no longer match. The output
layers are calibrated on the fixture clips so that random weights still produce blanks, spaces and varied tokens,
and the seed whose argmax decisions win by the widest margin is kept; the Swift port then reproduces the tokens
exactly as long as its outputs differ by less than half that margin.
"""

import string
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import torch
from gigaam.model import GigaAMASR, GigaAMDualASR
from gigaam.preprocess import FeatureExtractor
from gigaam.vad_utils import GigaAMVAD
from omegaconf import OmegaConf
from sentencepiece import SentencePieceProcessor

FIRST_SEED: Final = 1
SEED_ATTEMPTS: Final = 200
LOGIT_SPREAD: Final = 8.0
BLANK_SHARE: Final = 0.6
WORD_START_SHARE: Final = 0.2
CALIBRATION_PASSES: Final = 2
PARAMETER_SPREAD: Final = 0.25
WORD_START: Final = "\u2581"

RAW_VOCABULARY: Final = [" ", "'", *string.ascii_lowercase, *"абвгдежзийклмнопрстуфхцчшщъыьэюя"]
FORMATTED_VOCABULARY: Final = [*RAW_VOCABULARY, *string.ascii_uppercase, *"АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ", *",.?!-"]
VOCABULARY_BY_STYLE: Final = {"formatted": FORMATTED_VOCABULARY, "raw": RAW_VOCABULARY}
CHARACTERS: Final = "characters"
MULTILINGUAL: Final = "multilingual-zapformer"
TOKENIZERS: Final = Path(__file__).resolve().parents[1] / "tokenizers"

PREPROCESSOR: Final = {
    "_target_": "gigaam.preprocess.FeatureExtractor",
    "sample_rate": 16000,
    "features": 64,
    "win_length": 320,
    "hop_length": 160,
    "n_fft": 320,
    "mel_scale": "htk",
    "mel_norm": None,
    "center": False,
}

# The v4 checkpoints spell out the mel band limits that v3 and Multilingual leave at the same defaults.
# The symbols a v4 transducer emits per frame at most, which v3 leaves to the reference default; Multilingual v2 is
# stricter.
MAX_SYMBOLS: Final = 10
MULTILINGUAL_MAX_SYMBOLS: Final = 3

V4_PREPROCESSOR: Final = {**PREPROCESSOR, "lowfreq": 0, "highfreq": 8000}

EXACT_BUFFERS: Final = "exact"
ROUNDED_BUFFERS: Final = "rounded"
FEATURE_BUFFERS: Final = (EXACT_BUFFERS, ROUNDED_BUFFERS)


def round_feature_buffers(extractor: FeatureExtractor) -> None:
    """Rounds the Hann window and the mel filters to bfloat16 in place, as every GigaAM v3 checkpoint stores them.

    The reference computes features with the buffers of the checkpoint, so rounding changes bands far below the
    loudest one. The v4 and VAD checkpoints store the exact buffers.
    """

    mel = extractor.featurizer[0]
    for buffer in (mel.spectrogram.window, mel.mel_scale.fb):
        buffer.copy_(buffer.bfloat16().float())


def feature_extractor(buffers: str) -> FeatureExtractor:
    """The reference feature extractor of the tiny models with exact or rounded buffers."""
    extractor = FeatureExtractor(**{key: value for key, value in PREPROCESSOR.items() if key != "_target_"})

    if buffers == ROUNDED_BUFFERS:
        round_feature_buffers(extractor)

    return extractor


CONFORMER: Final = {
    "_target_": "gigaam.encoder.ConformerEncoder",
    "feat_in": 64,
    "n_layers": 2,
    "d_model": 32,
    "subsampling": "conv1d",
    "subs_kernel_size": 5,
    "subsampling_factor": 4,
    "ff_expansion_factor": 4,
    "self_attention_model": "rotary",
    "pos_emb_max_len": 5000,
    "n_heads": 2,
    "conv_kernel_size": 5,
    "conv_norm_type": "layer_norm",
    "flash_attn": False,
}

ZAPFORMER: Final = {
    "_target_": "gigaam.encoder.ZapformerEncoder",
    "activation": "SiLU",
    "causal_frontend": True,
    "chunk_size": [-1, 4, 8, 16],
    "conv_params": "5,0,5",
    "downsampling_factor": "1,2,1",
    "dual_mode": True,
    "encoder_dim": "16,24,16",
    "feedforward_multiple": "4,4,4",
    "frontend_channels": "4,4,8",
    "in_channels": 64,
    "num_encoder_layers": "1,2,1",
    "num_heads": "2,2,2",
    "query_head_dim": "8,8,8",
    "value_head_dim": "8,8,8",
    "window_size": [[-1, -1], [32, 0], [32, 0], [32, 0]],
    "flash_attn": False,
}

# GigaAM Multilingual: the default swish activation, convolution in every stack, unequal feed-forward widths and
# language conditioning whose FiLM lands in two stacks of different widths.
MULTILINGUAL_ZAPFORMER: Final = {
    **{key: value for key, value in ZAPFORMER.items() if key != "activation"},
    "conv_params": "5,3,5",
    "feedforward_multiple": "4,3,4",
    "dropout": 0.05,
}

LANGUAGE_CONDITIONING: Final = {
    "languages": ["ru", "en", "kk"],
    "num_slots": 4,
    "embedding_dim": 8,
    "default_tag": None,
    "init": "normal",
    "unknown_policy": "raise",
    "film": {"enabled": True, "every_n": 2, "placement": "every_n", "layers": None},
    "late_fusion": {"enabled": True, "hidden": 16, "fusion": "mlp", "activation": "relu", "dropout": 0.0},
}

STREAMING: Final = {"contexts": [{"future_context_ms": ms, "left_context": 32} for ms in (160, 320, 640)]}

VAD: Final = {
    "model_name": "vad",
    "preprocessor": {key: value for key, value in PREPROCESSOR.items() if key not in ("mel_scale", "mel_norm")},
    "encoder": {
        **{key: value for key, value in CONFORMER.items() if key != "flash_attn"},
        "n_layers": 1,
        "d_model": 16,
        "conv_kernel_size": 15,
        "subs_kernel_size": 3,
        "pos_emb_max_len": 10000,
    },
    "head": {"_target_": "gigaam.decoder.CTCHead", "feat_in": 16, "num_classes": 1},
    "vad": {"window_sec": 10.0},
}


def _head(decoder: str, encoder_width: int, style: str, tokenizer: str, max_symbols: int | None) -> dict:
    """The `head` and `decoding` sections of a reference configuration.

    `tokenizer` is `characters` for the character vocabulary of `style`, or a SentencePiece model in `tools/tokenizers`.
    `max_symbols` limits the symbols a transducer emits per frame; `None` leaves the limit to the reference default.
    """

    if tokenizer == CHARACTERS:
        vocabulary = VOCABULARY_BY_STYLE[style]
        classes = len(vocabulary) + 1
        words = {"vocabulary": vocabulary}
    else:
        path = TOKENIZERS / tokenizer
        classes = SentencePieceProcessor(model_file=str(path)).vocab_size() + 1
        words = {"vocabulary": [], "model_path": str(path)}

    if decoder == "ctc":
        return {
            "head": {"_target_": "gigaam.decoder.CTCHead", "feat_in": encoder_width, "num_classes": classes},
            "decoding": {"_target_": "gigaam.decoding.CTCGreedyDecoding", **words},
        }

    limit = {} if max_symbols is None else {"max_symbols_per_step": max_symbols}

    return {
        "head": {
            "_target_": "gigaam.decoder.RNNTHead",
            "decoder": {"pred_hidden": 16, "pred_rnn_layers": 1, "num_classes": classes},
            "joint": {"enc_hidden": encoder_width, "pred_hidden": 16, "joint_hidden": 16, "num_classes": classes},
        },
        "decoding": {
            "_target_": "gigaam.decoding.RNNTGreedyDecoding",
            **words,
            **limit,
        },
    }


@dataclass(frozen=True, slots=True)
class TinyModel:
    """A tiny reference model shaped like a catalog model, and its seed from `gigaam-fixtures seeds`.

    `tokenizers` maps the style of each head to its tokenizer, as `_head` takes it.
    """

    identifier: str
    encoder: str
    decoder: str
    tokenizers: dict[str, str]
    seed: int

    @property
    def feature_buffers(self) -> str:
        """Conformer models stand for v3 and round the feature buffers as its checkpoints do."""
        return ROUNDED_BUFFERS if self.encoder == "conformer" else EXACT_BUFFERS

    @property
    def single_head_style(self) -> str:
        """The style of the only head of a Conformer model."""
        return next(iter(self.tokenizers))

    def configuration(self) -> dict:
        """The reference configuration of the model, with the non-size keys of its catalog counterpart."""

        if self.encoder == "conformer":
            style = self.single_head_style

            return {
                "model_name": self.identifier,
                "preprocessor": PREPROCESSOR,
                "encoder": CONFORMER,
                **_head(self.decoder, CONFORMER["d_model"], style, self.tokenizers[style], None),
            }

        multilingual = self.encoder == MULTILINGUAL
        encoder = MULTILINGUAL_ZAPFORMER if multilingual else ZAPFORMER
        width = int(encoder["encoder_dim"].split(",")[-1])
        max_symbols = MULTILINGUAL_MAX_SYMBOLS if multilingual else MAX_SYMBOLS
        e2e = _head(self.decoder, width, "formatted", self.tokenizers["formatted"], max_symbols)
        raw = _head(self.decoder, width, "raw", self.tokenizers["raw"], max_symbols)
        cfg = {
            "model_name": self.identifier,
            "preprocessor": PREPROCESSOR if multilingual else V4_PREPROCESSOR,
            "encoder": encoder,
            "heads": {"e2e": e2e["head"], "raw": raw["head"]},
            "decodings": {"e2e": e2e["decoding"], "raw": raw["decoding"]},
            "streaming": STREAMING,
            "encoder_autocast_dtype": "float32",
        }

        if multilingual:
            cfg["language_conditioning"] = LANGUAGE_CONDITIONING

        return cfg

    def build(self, seed: int, calibration: list[torch.Tensor]):
        """The model for a seed, with its output layers calibrated on mono 16 kHz waveforms."""
        torch.manual_seed(seed)
        cfg = OmegaConf.create(self.configuration())
        model = GigaAMASR(cfg) if self.encoder == "conformer" else GigaAMDualASR(cfg)
        model.eval()

        with torch.no_grad():
            ParameterNoise.apply(model)

            if self.feature_buffers == ROUNDED_BUFFERS:
                round_feature_buffers(model.preprocessor)

            for head, decoding in heads_and_decodings(model):
                OutputCalibration(model, head, decoding).apply(calibration)

        return model


class ParameterNoise:
    """Moves every trainable parameter off the value the reference initializes it to.

    The reference starts norm weights at 1, many biases and the Zapformer's convolution mean weights at 0, and the
    Zapformer's input and residual scales at fixed values. Left that way, a port that dropped the mean or ignored a
    norm's weights would still match. Each nonzero element is scaled by its own log-normal factor, which keeps its
    sign; each zero becomes normal noise. Random weights stay random.
    """

    @staticmethod
    def apply(model: torch.nn.Module) -> None:
        for parameter in model.parameters():
            if not parameter.requires_grad or not parameter.is_floating_point():
                continue

            noise = torch.randn_like(parameter) * PARAMETER_SPREAD
            parameter.copy_(torch.where(parameter == 0, noise, parameter * noise.exp()))


def heads_and_decodings(model) -> list[tuple[object, object]]:
    """Every head of a model with its decoding."""

    if hasattr(model, "heads"):
        return [(model.heads[name], model.decodings[name]) for name in model.heads]

    return [(model.head, model.decoding)]


class OutputCalibration:
    """Rescales the output layer of one head and sets its biases from the inputs it sees while decoding.

    Random weights favour a few classes whatever the input. Scaling every class to the same spread and centring it on
    the calibration inputs removes that preference, and two quantiles set how often blank and word starts win. A
    transducer's output layer sees predictor states that depend on its own decisions, so calibration repeats on the
    inputs the calibrated layer produces. Word starts are the space character or SentencePiece pieces that begin
    with `▁`.
    """

    def __init__(self, model, head, decoding) -> None:
        self.model = model
        self.head = head
        self.decoding = decoding
        self.layer = head.decoder_layers[0] if hasattr(head, "decoder_layers") else head.joint.joint_net[1]
        self.inputs: list[torch.Tensor] = []
        self.word_starts = word_starts(decoding.tokenizer)

    def apply(self, calibration: list[torch.Tensor]) -> None:
        for _ in range(CALIBRATION_PASSES):
            self._calibrate(calibration)

    def _calibrate(self, calibration: list[torch.Tensor]) -> None:
        self.inputs.clear()
        handle = self.layer.register_forward_hook(self._record)

        for waveform in calibration:
            length = torch.tensor([waveform.numel()])
            encoded, encoded_length = self.model.forward(waveform[None], length)
            self.decoding.decode(self.head, encoded, encoded_length)

        handle.remove()

        rows = torch.cat(self.inputs)
        weight = self.layer.weight.view(self.layer.weight.shape[0], -1)
        weight.mul_(LOGIT_SPREAD / (rows @ weight.T).std(0)[:, None])
        logits = rows @ weight.T
        bias = -logits.mean(0)
        logits += bias
        blank = logits.shape[1] - 1
        starts = torch.zeros(logits.shape[1], dtype=torch.bool)
        starts[self.word_starts] = True
        others = ~starts
        others[blank] = False
        gap = logits[:, others].max(1).values - logits[:, starts].max(1).values
        start_shift = torch.quantile(gap, WORD_START_SHARE)
        bias[starts] += start_shift
        logits[:, starts] += start_shift
        bias[blank] += torch.quantile(logits[:, :blank].max(1).values - logits[:, blank], BLANK_SHARE)
        self.layer.bias.copy_(bias)

    def _record(self, module, inputs, output) -> None:
        values = inputs[0]

        if isinstance(module, torch.nn.Conv1d):
            values = values.transpose(1, 2)

        self.inputs.append(values.reshape(-1, values.shape[-1]))


def word_starts(tokenizer) -> list[int]:
    """The ids of the tokens that start a word."""

    if tokenizer.charwise:
        return [tokenizer.vocab.index(" ")]

    return [index for index in range(len(tokenizer)) if tokenizer.id_to_str(index).startswith(WORD_START)]


# Each tiny model has the decoder and tokenizers of a catalog model: v3 E2E CTC, v3 RNN-T, v4 CTC and v4 RNN-T. The
# Multilingual v2 encoder keeps the v4 tokenizers: with its own, whose word separator is one standalone piece, no
# seed in 200 writes enough words.
TINY_MODELS: Final = (
    TinyModel("tiny-conformer-ctc", "conformer", "ctc", {"formatted": "v3_e2e_ctc_tokenizer.model"}, seed=95),
    TinyModel("tiny-conformer-rnnt", "conformer", "rnnt", {"raw": CHARACTERS}, seed=15),
    TinyModel("tiny-zapformer-ctc", "zapformer", "ctc", {"formatted": CHARACTERS, "raw": CHARACTERS}, seed=13),
    TinyModel(
        "tiny-zapformer-rnnt",
        "zapformer",
        "rnnt",
        {"formatted": "v4_rnnt_e2e_tokenizer.model", "raw": "v4_rnnt_raw_tokenizer.model"},
        seed=127,
    ),
    TinyModel(
        "tiny-multilingual-rnnt",
        MULTILINGUAL,
        "rnnt",
        {"formatted": "v4_rnnt_e2e_tokenizer.model", "raw": "v4_rnnt_raw_tokenizer.model"},
        seed=52,
    ),
)


def tiny_vad(seed: int) -> GigaAMVAD:
    torch.manual_seed(seed)
    model = GigaAMVAD(VAD).eval()

    with torch.no_grad():
        ParameterNoise.apply(model)

    return model


class DecisionRecorder:
    """Records the logits of every greedy decision each head takes, and the smallest gap between the two best.

    Rows are recorded in decision order. A transducer scores a window of frames at once, but only the rows up to
    its first non-blank symbol are decisions, and rows past the last frame repeat it.
    """

    def __init__(self, model) -> None:
        self.smallest = float("inf")
        self._rows: dict[int, list[torch.Tensor]] = {}
        self._handles = []

        for head, decoding in heads_and_decodings(model):
            self._rows[id(head)] = []
            if hasattr(head, "decoder_layers"):
                hook = _CTCDecisions(self, id(head))
                self._handles.append(head.decoder_layers.register_forward_hook(hook))
            else:
                hook = _TransducerDecisions(self, id(head), decoding.blank_id)
                self._handles.append(head.joint.joint_net.register_forward_hook(hook))

    def take(self, head) -> torch.Tensor:
        """The decision logits recorded for a head since the last call, one row per decision."""
        rows = self._rows[id(head)]
        self._rows[id(head)] = []

        return torch.cat(rows) if rows else torch.empty(0)

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()

    def add(self, head_id: int, logits: torch.Tensor) -> None:
        logits = logits.float()
        self._rows[head_id].append(logits)

        if logits.shape[0] > 0:
            top = logits.topk(2, dim=-1).values
            self.smallest = min(self.smallest, float((top[:, 0] - top[:, 1]).min()))


class _CTCDecisions:
    """Every frame of a CTC head's output is a decision."""

    def __init__(self, recorder: DecisionRecorder, head_id: int) -> None:
        self.recorder = recorder
        self.head_id = head_id

    def __call__(self, module, inputs, output) -> None:
        self.recorder.add(self.head_id, output.transpose(1, 2).reshape(-1, output.shape[1]))


class _TransducerDecisions:
    """The decisions in a transducer joint output of shape `[batch, window, 1, classes]`."""

    def __init__(self, recorder: DecisionRecorder, head_id: int, blank_id: int) -> None:
        self.recorder = recorder
        self.head_id = head_id
        self.blank_id = blank_id

    def __call__(self, module, inputs, output) -> None:
        for joint_input, logits in zip(inputs[0][:, :, 0], output[:, :, 0], strict=True):
            emitted = (logits.argmax(-1) != self.blank_id).nonzero()
            count = int(emitted[0]) + 1 if len(emitted) else self._distinct_frames(joint_input)
            self.recorder.add(self.head_id, logits[:count])

    @staticmethod
    def _distinct_frames(joint_input: torch.Tensor) -> int:
        """The window length without its trailing repeats of the last frame."""

        count = joint_input.shape[0]
        while count > 1 and torch.equal(joint_input[count - 1], joint_input[count - 2]):
            count -= 1

        return count
