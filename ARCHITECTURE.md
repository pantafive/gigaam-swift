# Architecture

gigaam-swift runs the [GigaAM](https://github.com/salute-developers/GigaAM) speech recognition models on Apple
Silicon through [mlx-swift](https://github.com/ml-explore/mlx-swift). The reference PyTorch implementation is the
specification: every component is ported to match it numerically, and golden fixtures produced by it are the
tests.

## Goals

- A small public API that third-party apps can adopt and that survives changes of the model architectures.
- Output identical to the reference implementation on the same weights: the same text, the same word times. GigaAM
  Multilingual differs in where segments of long audio end (see Long audio).
- Recognition of recordings of any length with word timestamps, and streaming recognition of live audio.
- No Python, no network access after the model download, no global state.

Out of scope: training and fine-tuning, the SSL and emotion models, ONNX, batching several recordings into one
pass, beam search and language models.

## Public API

The [API sketch](Sources/GigaAM) declares every public symbol with documentation; the bodies trap until the
phase that implements them. The surface:

| Symbol | Role |
| --- | --- |
| `GigaAMModel` | The catalog of supported checkpoints: `v3CTC`, `v3RNNT`, `v3E2ECTC`, `v3E2ERNNT`, `v4CTC`, `v4RNNT`, `multilingualV2RNNT`. |
| `TranscriptStyle` | `formatted` (punctuation, casing, digits; the reference `e2e` head) or `raw` (lowercase words). |
| `ModelStore` | A directory of downloaded models; downloads pinned revisions and verifies SHA-256 digests. |
| `Transcriber` | An actor that holds one loaded model and recognizes files, PCM buffers and sample arrays. |
| `Segmentation` | How audio is split into passes of at most 30 s: whole when short, at pauses found by voice activity detection, or at caller ranges. |
| `Transcript` | Segments with text, start and end, and timed words. |
| `TranscriptionProgress` | The complete share of a transcription, reported through an optional `progress` closure of `transcribe`. |
| `TranscriptionStream` | Streaming recognition of live audio for v4 models; returns final words and a pending tail. |
| `GigaAMError` | The one error type; a `code` to match and a `message` for logs. |

Rules that keep the surface stable:

- No MLX, Accelerate or reference concepts (heads, encoders, tokens, frames) in public signatures. Internals
  change between architectures without touching the API, and an mlx-swift upgrade is never a breaking change.
  The package enables `InternalImportsByDefault`, so the compiler rejects an internal type that leaks.
- Value types are `Sendable` structs; the two reference types are actors.
- Sets that grow over time are structs with static members, not enums: `GigaAMModel`, `GigaAMError.Code`,
  `Segmentation`. Adding a model or an error code is a minor release, because no client switch over them can be
  exhaustive. `TranscriptStyle` is a closed enum: the models have exactly two kinds of output.
- Every throwing function uses typed throws `throws(GigaAMError)`. Cancellation is the code `cancelled`.
- New options arrive as parameters with default values, so existing call sites keep compiling.
- Value types that apps may build themselves (`Transcript`, `StreamingUpdate`, `DownloadProgress`,
  `TranscriptionProgress`, `GigaAMError`) have public initializers, so apps can test their own handling of results
  and failures.
- `Transcript` and its nested types are `Codable` with synthesized keys, which makes the property names a stored
  format: apps keep transcripts on disk. A property added later is optional or decoded with a default, so stored
  transcripts keep decoding.

### Decisions in the API

**Text style.** Version 4 checkpoints have two output heads, `e2e` and `raw`, on one encoder; version 3 bakes the
style into the checkpoint. The API exposes the style, not the heads: `GigaAMModel.styles` lists what a model
produces, and `transcribe(…, style:)` picks one, defaulting to formatted text when the model has it. Asking v3
for a style its checkpoint lacks throws `unsupportedStyle`. The alternative, a style per transcriber, would make
an app that needs both styles from v4 load the weights twice. With a style per call it loads them once but still
runs the encoder once per style; a method that returns every requested style from one encoder pass, as the
reference long-form path does, can be added without breaking the API when an app needs it.

**Streaming capability.** Streaming exists only for v4 models. `Transcriber.makeStream(lookahead:)` throws
`unsupportedLookahead` for v3 and for lookaheads other than 160, 320 and 640 ms; `GigaAMModel.streamingLookaheads`
lets an app hide the option beforehand. A separate streaming model type would turn the v3 case into a compile
error, but the stream would then need its own copy of the 500 MB weights or a second way to share them. The
stream shares the transcriber's weights and queue instead, and the capability is checked the same way as the
text style.

**Long audio.** The model recognizes at most 30 seconds in one pass. The reference recognizes audio of up to
30 seconds whole in `transcribe`, rejects longer audio there and offers `transcribe_longform`, which splits speech
at pauses found by the GigaAM voice activity detector (VAD). This library accepts audio of any length in every
`transcribe` method:

- `Segmentation.automatic(maximumSegmentDuration:minimumPauseDuration:)`, the default, behaves like the
  reference: audio of up to `maximumSegmentDuration` (30 seconds by default) is one segment without VAD, so a
  short or quiet utterance is never dropped as silence; longer audio is segmented as `transcribe_longform` does.
- `Segmentation.voiceActivity(maximumSegmentDuration:minimumPauseDuration:)` runs the VAD whatever the length,
  for apps that want silence and noise skipped in short clips too.
- `Segmentation.ranges(_:)` bypasses the VAD for apps that already know where speech is, for example from their
  own VAD or speaker diarization. Ranges are clamped to the audio, and each range of 30 seconds or less is one
  segment, even when it is empty. A longer range is split by the VAD inside it, or into equal parts of at most
  30 seconds when the VAD finds no speech there.

The options default to the reference values 30 s and 0.7 s. The VAD's internal thresholds keep the reference
values: speech probability 0.5 to start and 0.35 to end, 0.1 s minimum speech and silence, 0.2 s padding. The
minimum pause is clamped to half the segment limit. The reference cuts speech that runs without a pause into pieces of
at most the limit minus the larger of the pause and twice the padding, minus 1 ms. The clamp keeps those pieces at
about half a segment or longer; as the pause nears the limit, they shrink towards zero, and above the limit the
reference fails.

GigaAM Multilingual often drops the last word of a segment that ends in the padding after speech, in the reference
long form as in the library. For that model the library ends each segment where its speech ends: at the end of the
last speech interval that starts before the segment ends and ends after it starts. A segment cut inside speech keeps
its end. The rule applies wherever the VAD segments, `Segmentation.ranges` longer than 30 seconds included. On a
Russian recording with pauses it halves the word error rate of Multilingual, from 13.3 % to 6.7 %, and leaves a mixed
Russian and English one unchanged. The v3 and v4 models keep the reference ends and with them the reference output:
the same rule helps some of them and hurts others, for example v3 CTC from 6.7 % to 13.3 % on the first recording.

Trade-offs: every model download includes the 5 MB VAD weights, and segmentation of long audio adds a pass of a
five-layer Conformer of width 128. In exchange segment borders fall into pauses, silence costs no recognition, and
the output of v3 and v4 matches the reference long-form transcription. Speech that runs longer than the limit without a pause
is cut where the VAD is least sure of speech, as in the reference, and that cut may split a word. The rejected
alternatives were rejecting long audio like the reference, which pushes segmentation into every app, and fixed
30-second windows with overlap, which need heuristic word merging at borders and recognize silence.

**Progress.** `transcribe(…, progress:)` reports one `fractionCompleted` that only grows and ends at exactly 1.
Recognition fills it in proportion to recognized segment duration. The VAD pass fills a fixed first 5%: it costs
about 0.8 s per five minutes of audio against about 30 s of recognition with v4 RNN-T, yet without its own reports
a bar would stand still for about 10 s per hour of audio. Separate completed and total durations were rejected:
the recognized total is unknown until the VAD finishes, so a bar built on them would jump back.

**Model source.** `ModelStore` downloads with `URLSession` from Hugging Face. The library pins each model to a
repository revision and the SHA-256 digest of every file, so one library version always runs the same weights.
A downloader with pinning and digest checks is about 200 lines; depending on swift-transformers or
swift-huggingface instead would add a package graph to every app for that. Apps choose the directory; models are
not bundled. `Transcriber(contentsOf:)` loads a model directory that the app manages itself.

## Models

| Model | Encoder | Decoder | Styles | Streaming | Languages |
| --- | --- | --- | --- | --- | --- |
| v3 CTC, v3 RNN-T | Conformer | CTC, RNN-T | raw | no | Russian |
| v3 E2E CTC, v3 E2E RNN-T | Conformer | CTC, RNN-T | formatted | no | Russian |
| v4 CTC, v4 RNN-T | Zapformer | two CTC or two RNN-T heads | formatted, raw | 160, 320, 640 ms | Russian, English |
| Multilingual v2 RNN-T | Zapformer with language conditioning | two RNN-T heads | formatted, raw | 160, 320, 640 ms | 21 languages |
| VAD (internal) | Conformer, 5 layers | one-class CTC | — | — | — |

Encoders, from the reference configurations:

- **Conformer (v3)**: 64 log-mel features, stride-4 Conv1d subsampling, 16 layers of width 768 with 16 heads,
  rotary position attention, convolution kernel 5.
- **Zapformer (v4)**: a causal Conv2d front end with 16, 32 and 64 channels, then three stacks of 4, 11 and 4
  layers of widths 768, 1024 and 768. The middle stack runs at half the frame rate. The model was trained with
  both full attention and chunked attention with a left context of 32 frames; the second makes streaming
  possible.
- **Zapformer (Multilingual v2)**: the same structure with front-end channels 16, 64 and 128, stacks of 7, 12 and
  6 layers of widths 1024, 1280 and 1024, and the reference `swish` activations (two shifted SiLUs) in place of
  SiLU. A language embedding scales and shifts the output of every fourth layer (FiLM) and feeds a late-fusion
  MLP after the encoder norm. The library uses the automatic-language embedding, the checkpoint's default.

Decoders, both greedy as in the reference: CTC takes the argmax per frame and collapses repeats and blanks;
RNN-T runs a one-layer LSTM predictor of width 320 and a joint network, emitting at most 10 symbols per frame.
Tokenizers are character vocabularies (v3 CTC and RNN-T, v4 CTC) or SentencePiece vocabularies (v3 E2E,
v4 RNN-T, Multilingual v2).

## Pipeline

```text
file / AVAudioPCMBuffer / [Float]
  → 16 kHz mono Float32 (AVAudioConverter)
  → segmentation (whole audio, VAD or caller ranges) → segments of ≤ 30 s
  → per segment: log-mel features (64 bins, 20 ms window, 10 ms hop, no centering)
  → encoder (Conformer or Zapformer) → one frame per 40 ms
  → head of the requested style → greedy CTC or RNN-T decoding → tokens with their frame indices
  → text from the vocabulary; words from tokens grouped at word boundaries
  → times = frame × (segment samples / 16 000 / frame count) + segment start
```

Word timing follows the reference `frames_to_words`: a word starts at the frame of its first token and ends one
frame after its last token. A word boundary is a SentencePiece `▁` prefix or a space character.

### Memory

Peak memory is bounded by one segment, not by the length of a recording. Audio is read forward in passes: one
`AVAudioConverter` converts the source in order and the reader keeps only the samples a later request may still
need, so samples do not depend on how they are requested. While it reads toward a range, it drops the samples before
the range's start, so silence between segments is never held: a read holds at most its range and one chunk. The VAD pass reads the audio in its 10-second windows, as
the reference `speech_probabilities` does, keeping only the speech probabilities (25 values per second); a second
pass reads the planned segments in order of their start. An hour of 16 kHz Float32 audio would be 230 MB in memory,
a 30-second segment is 2 MB. Callers that pass a buffer, or `[Float]` at another rate than 16 kHz, already hold the
whole audio; the reader converts it in chunks. A temporary 16 kHz file would make seeking trivial but writes the
user's audio to disk; seeking with a fresh converter would make samples depend on where a read starts.

The library evaluates the MLX graph once per segment and never calls MLX's process-wide setters: no default
device, no cache limit, no memory limit. Device placement goes through `Device.withDefaultDevice` and explicit
streams. MLX keeps freed GPU buffers in a process-wide cache for reuse, up to a limit of about the device's RAM.
Segments of different lengths rarely reuse each other's buffers, so the cache grew by every segment's working set:
Multilingual v2 reached 21.7 GB on 20 segments of distinct lengths. The library therefore frees the cache after
each segment with `MLX.Memory.clearCache()`, which bounds the process to the weights and one segment's buffers
(4.8 GB on the same input). The cache is shared with every other MLX user in the app: the call frees their cached
buffers too and runs under MLX's process-wide evaluation lock. With another MLX user computing in parallel, v4 cost
it no measurable throughput; the cost with Multilingual v2 is not yet measured on an idle machine. The cache limit
itself (`MLX.Memory.cacheLimit`) stays the app's decision.

## Streaming

`TranscriptionStream` keeps the state of one utterance: its resampler, the samples of an incomplete feature window,
the features of an incomplete chunk, the cached history of every Zapformer layer and the decoder state of the
selected head. Weights stay in the transcriber. Each `append` converts the audio to 16 kHz mono with one
`AVAudioConverter` per utterance, computes features for complete windows, runs the encoder over complete chunks of
`lookahead` audio and decodes the new frames. The first piece fixes the audio format of the utterance. `finish`
flushes the resampler and the partial chunk, padded with silence, publishes the last word and resets the state;
a cancelled `finish` resets it without publishing. A cancelled `append` keeps its converted audio without recognizing
it, and the next `append` or `finish` recognizes it, so cancellation never shifts later word times.

The encoder follows the reference `GigaAMStreaming`. Every layer caches the last 32 front-end frames, at its stack's
rate, of its input, of its stream after the first feed-forward and of its convolution module's input; the front end
caches the past frames of its four convolutions. Attention sees the keys of the query's chunk and of the window
trained for the lookahead, rotary positions start at the oldest cached frame, and the convolution module's future
taps stop at the end of the chunk. The reference encodes all chunks that are ready at a call together; the library
encodes one chunk at a time, so its words do not depend on how the audio is split, and it equals the reference when
every call brings at most one chunk.

Greedy decoding continues across chunks and never revises emitted tokens, so a word is final once the next word has
started; the text after the last word start is `pendingText`. The encoder and decoder state does not grow with the
utterance, since the caches hold 32 frames; the session keeps the utterance's token ids and their frames, two
integers per token, and each call turns only unpublished tokens into words. In a one-off Release measurement on an
Apple silicon Mac, with another CPU-bound job running, 320 s of speech in 150 ms pieces took at most about 18 ms per
call with a 160 ms lookahead (real-time factor 0.12) and 5 ms with 640 ms, with v4 CTC and RNN-T alike; time per call and memory stayed flat from the first
minute to the last. Word times lie on the 40 ms encoder grid, and `finish` clamps the last word's end to the length of the utterance, as the reference does.

## Concurrency

`Transcriber` is an actor whose executor is its own serial `DispatchSerialQueue`. Recognition takes seconds of
synchronous MLX work; on the cooperative thread pool it would block one of the few threads that all Swift tasks
of the app share. MLX arrays are not `Sendable` and never leave the actor: callers send audio in and receive value
types.

Loading weights is the same kind of work, but an actor's `async` initializer is not isolated to its executor until
every stored property is set. The initializer therefore creates the queue first, loads and evaluates the weights
on it through a checked continuation, and only then assigns the properties.

A `TranscriptionStream` uses the executor of the transcriber that created it, so all MLX work on one set of
weights is serialized. The unit of serialization is a segment or a VAD window, not a call: `transcribe` suspends
and checks for cancellation between them, so a live stream on the same transcriber waits at most one unit, about a
second of GPU time, for each concurrent recognition of a long file. Interleaving is safe because a call keeps its progress in local state and
the actor holds only the immutable weights. Parallel recognition means several transcribers.

## Model format and store

The library reads one format for every model, produced by the conversion tool in `tools/`:

```text
<model directory>/
  gigaam.json          format version, architecture and its hyperparameters, feature extraction,
                       heads with style, decoder kind and vocabulary, streaming contexts
  model.safetensors    weights under their reference names, convolution kernels moved to channels-last,
                       with the feature window and mel filters in float32
  vad/
    gigaam.json        the voice activity detector in the same format
    model.safetensors
  LICENSE              the GigaAM license
  SOURCE.json          URL and SHA-256 of every reference file read, gigaam and converter commits
```

The feature window and mel filters are the checkpoint's buffers, not values recomputed from the settings: every v3
checkpoint stores them rounded to bfloat16 and the reference computes with them. Exact buffers change bands 60 to
100 dB below the frame's loudest band by several units; on the real v3 models that moved encoder outputs by up to 0.16
and reversed a close decision on a 25-second clip. With the checkpoint's buffers the four v3 models write the
reference text on the speech clips and their encoder outputs from audio differ from it by at most 8e-5. The
converter fails on any tensor of the model state it does not export, so a buffer cannot be dropped silently again.
gigaam loads each model from a temporary directory of links to the pinned files, so a file outside the pins fails
the conversion, and a file named like the model in the working directory, which gigaam would unpickle first, stops
it. `SOURCE.json` names gigaam only at its pinned commit and marks the converter modified when `tools/` differs from
its commit, untracked files included.

Tokenizers are stored as the vocabulary list in `gigaam.json`, with the text a SentencePiece tokenizer writes for
its unknown piece (` ⁇ ` by default, a space for the v4 RNN-T raw tokenizer): decoding needs only these, so the
library has no SentencePiece or protobuf dependency. The loader refuses a `gigaam.json` whose major format version
it does not know and feature extraction larger than any GigaAM model's (a window above 4096 samples or more than
512 mel bands), so a damaged file is an invalid model instead of an out-of-memory crash. Before MLX reads
`model.safetensors`, the loader checks that every tensor of its header lies within the file and holds exactly the
bytes of its shape and dtype, which mlx-swift before 0.32.2 does not check. Every tensor of the file must be read
by a layer, so a tensor this library does not know is an invalid model instead of being ignored; the only ones
skipped are the copies of the Zapformer rotary tables under each stack, bit-equal to the shared tables. The feature
window and mel filters must be stored in float32 and be finite. The loader then computes every tensor a layer
took, in float32, a few at a time, so a file that cannot be read fails loading instead of stopping the process at
the first recognition, and each file tensor is freed once converted: loading v4 RNN-T peaks at about 920 MB.

The ai-sage repositories cannot be read directly: v3 ships a pickled PyTorch checkpoint, and both versions use PyTorch
tensor layouts and SentencePiece model files. Converted models are published on Hugging Face, one repository per model,
`pantafive/gigaam-<identifier>-mlx`, each with the GigaAM MIT license from the pinned `gigaam` package; the catalog in
the library pins their revisions and digests. `gigaam-publish` uploads a conversion from a commit of `main` and writes
that catalog; a reconversion that changes only `SOURCE.json` keeps the published revision. The converter writes each
model directory under a temporary name and renames it into place, finishes a killed run's leftovers when it starts, and
refuses a symbolic link in place of a model directory. It rebuilds `catalog.json` from every model directory on disk,
with its format version, so the listed digests are those of the files an upload sends.

`ModelStore` keeps a model in `<store>/<identifier>/<revision>/`, a model directory as above. Library versions
that pin different revisions, and apps that share the default store in the user's caches, then never see each
other's files as damaged, and a loaded model never mixes files of two revisions. A download writes every file into
a temporary directory inside the store, on the same volume, verifies every digest and then renames the directory
to its revision in one atomic step. A revision directory therefore exists only when it is complete and verified:
`isDownloaded` checks that it exists and hashes nothing, and `remove` deletes only the pinned revision.
`removeOtherRevisions` deletes the revisions earlier library versions downloaded; apps call it after an upgrade, and
the store never deletes them by itself, because another app or library version may share it. Each file
streams to disk through a `URLSession` data task and is hashed as it arrives, so verifying adds no second read; an
HTTP error is `downloadFailed`, not a digest mismatch. A transfer stops at the pinned size of its file, so a longer
or endless body cannot fill the disk. Files and directories are flushed with `F_FULLFSYNC` before the rename: after a
power loss, a revision directory never holds data that did not reach the disk. A failed or cancelled download deletes
its temporary directory and the next one starts from zero; a download also deletes temporary directories that
nothing wrote for an hour, which killed processes left. When two downloads of one revision race, the second rename fails onto
the complete directory of the first, and that counts as success. A model
without a pinned release is reported as not downloaded, and `download` throws `downloadFailed`; a tier 1 test
requires a release for every catalog model.

Every tensor keeps the dtype of its checkpoint: the ai-sage checkpoints store the encoders in float16 and the heads,
the feature buffers and the VAD in float32, so the conversion loses nothing. `gigaam-convert` downloads each
checkpoint and tokenizer, checks its pinned SHA-256 before anything unpickles it, and fails unless the written weights
equal the checkpoint bit for bit. The library upcasts the weights to float32 when it loads them and computes in
float32, as the reference runs the v4 encoder too. The v4 CTC encoder is sensitive to rounding: the reference's own
float32 outputs differ from float64 by up to 2.9e-4 at a magnitude of 6, against 1.5e-5 for v4 RNN-T. In a one-off
measurement on the three speech clips, the library's v4 CTC encoder matched the reference within 4.2e-4 from the
same features and 6.6e-4 from audio, v4 RNN-T within 1.5e-5 and 2.3e-5; tier 2 checks the transcripts.

## Package layout

```text
Sources/GigaAM/            public API at the top level; internal subdirectories:
  Audio/                   decoding and resampling to 16 kHz mono
  Features/                log-mel spectrogram (MLX FFT)
  Encoders/Conformer/      v3 encoder and the VAD encoder
  Encoders/Zapformer/      v4 and Multilingual v2 encoder, full context and streaming
  Decoding/                CTC and RNN-T heads, greedy decoders, vocabularies, word timing
  Segmentation/            VAD inference and segment planning
  Store/                   catalog of pinned models, downloader, model directory loader
Tests/GigaAMTests/         unit tests and parity tests against small fixtures, run on every pull request
Tests/GigaAMModelTests/    end-to-end tests with the real weights
tools/                     Python: golden fixture generator and weight converter, with pinned dependencies
```

Components that parity tests exercise directly are declared `package`, visible to the tests and invisible to
apps; tests do not need `@testable import`.

## Performance

The earlier Swift port showed where MLX inference loses time; the port avoids each:

- One lazy MLX graph per encoder pass, evaluated once. Evaluating after every layer prevents kernel fusion and
  synchronizes the GPU dozens of times per segment.
- Log-mel features through MLX's FFT in the same graph as the encoder, not a direct O(N²) transform.
- Greedy decoding with the argmax on the GPU. CTC reads back the labels of a whole segment at once. RNN-T
  decoding scores a window of eight frames per joint call while the predictor output is unchanged, as the
  reference does, and reads back those eight labels.

## Testing

Golden fixtures come from the reference implementation at a pinned commit, generated by `tools/` on short clips:
Russian and English public-domain speech (LibriVox) and synthetic signals. Each fixture stores the audio and the
reference intermediates: log-mel features, encoder output, head outputs, tokens with frames, text and word times.

Two tiers keep the pull request job fast without skipping tests:

1. `GigaAMTests`, on every pull request. Unit tests of each component, and parity tests on models with the real
   architectures but tiny random weights (two layers, width 32), generated and run through the reference by the
   fixture tool. The tool moves every parameter off the value the reference initializes it to, so a unit scale or norm weight the port ignores changes the outputs. Each tiny model has the decoder and tokenizers of a catalog model (v3 E2E CTC, v3 RNN-T, v4 CTC,
   v4 RNN-T), so both decoders meet both character and SentencePiece vocabularies. They exercise every code path,
   including the converter's layout mapping, with about 7.5 MB of fixtures. The fixtures live in
   [gigaam-swift-fixtures](https://github.com/pantafive/gigaam-swift-fixtures), and `scripts/fetch-fixtures.sh` copies
   them at the commit pinned in `Tests/fixtures.revision`.
2. `GigaAMModelTests`, with the real weights: each model, in each style it has, transcribes the speech clips whole
   and the clips joined by pauses through the VAD, and must give the texts, words, segment bounds and times of the
   reference `transcribe` and `transcribe_longform` (`gigaam-reference` writes them). For Multilingual the long
   form is the reference recognition of the segments ended at speech, as the library ends them. The tests read the models
   that `gigaam-convert` wrote from `GIGAAM_MODELS`, or download the pinned releases through `ModelStore` into
   `GIGAAM_MODEL_STORE`, and fail without either, as does a model missing from that directory, so a run that lost
   the variable cannot pass; tier 1 runs pass `-skip-testing:GigaAMModelTests`. The `models` job downloads them,
   on pushes to `main` and on manual dispatch, with the store cached.

Tolerances live in one table in the tests, each with the reason for its size. Log-mel features match within 2e-3
in bands at most 60 dB below their frame's loudest band, within 3e-2 down to 100 dB, and within 1e-4 as power
relative to that band everywhere: the FFT rounds relative to the frame's energy, so quieter bands are only as exact
as the frame is loud, and deeper bands hold the float32 rounding noise of both implementations. Features are checked
with the exact buffers of v4 and the bfloat16 buffers of v3, and the tiny Conformer models round theirs as v3 does. Encoder
outputs in float32 match within 3e-5 (measured 5.2e-6). The VAD's speech probabilities from audio match within
1e-4 (measured 1.6e-5); the sigmoid compresses the log-mel drift that reaches the recognition logits. Segment planning
is plain arithmetic in `Double` that keeps the reference's order of operations and epsilons, so its boundaries match
the reference's within 1e-6 on the cases in `segmentation.json`.

A tiny-model fixture stores the eight best classes of every greedy decision of its heads with their logits, and
records the smallest gap between the two best classes of any decision, the decision margin. Those logits must match
within half the margin and at most 1e-3 (`Tolerance.decisionLogits`), and every other class must stay below the
eighth logit plus that tolerance: no error below half the gap can reverse a decision, and a transducer then feeds
the same tokens to its predictor, so a token mismatch always shows up first as a logit mismatch. Tokens, text
and word times must then be identical. Each stage is compared from the reference's inputs: features from audio,
encoder outputs from reference features, decision logits from reference encoder outputs. On Apple silicon the encoder
differs by 5.2e-6 and the decision logits by at most 2 % of their budget. From audio, the log-mel rounding in quiet
bands reaches the decision logits, so end-to-end tests compare tokens, text and word
times only. The `tools` job runs the heads of the pinned weights on the pinned encoder outputs with PyTorch on
Linux, reports how much of this budget their logits drift from the ones recorded on a Mac, and fails above half. If
MLX on Metal exceeds a budget, the plan is to compare
tokens only at decisions whose own gap exceeds twice the measured error, with the reference tokens fed to the
transducer's predictor, instead of loosening the bound. With float16 weights the text and word times on the fixture
clips must still match.

The reference loads every file with ffmpeg, and the library mixes channels to mono with the weights `ffmpeg -ac 1`
applies, without normalization: front left and right √½ (so identical stereo channels are 3 dB louder than either),
center 1, LFE 0, surround and back channels ½. Channels without positions take ffmpeg's default layout for their
count, up to 7.1; more than eight such channels are averaged. It resamples with
AVAudioConverter, whose filter differs from ffmpeg's: on a 44.1 kHz stereo clip the samples differ by 0.2 % of the
signal (`resampling.safetensors`, bound 2 %). Tokens on tiny models are no test of resampling: the reference itself
changes their tokens when a clip goes from 16 kHz to 44.1 kHz and back. Token parity of resampled audio is a tier 2
test on real models. Files at 16 kHz in Float32 or 16-bit PCM are read without a converter and stay bit-exact.

Long-form recognition is compared with the reference `transcribe_longform` on `ru-long`, with fixed speech
probabilities in place of the VAD (`long-form.json`) and a segment limit of 8 s, so that speech is merged, cut and
split. The reference runs one segment per batch for the fixture, as the library does, since batches pad shorter
segments. Segment bounds match within 1e-6 and texts exactly; the reference rounds word times to milliseconds and
the library does not, so words match within 5e-4. The tiny Multilingual model is compared with the reference
recognition of the segments ended at speech (`ended_boundaries`).

Streaming is compared with `GigaAMStreaming` fed `ru-short` in packets of 2,400 samples, shorter than the shortest
chunk. On the tiny v4 models, for every lookahead and head, the tokens, their frames and the words of every packet
must match from audio, and the decision logits from the reference features: the log-mel drift from audio reaches
streaming logits as much as offline ones. Features computed piece by piece
match those of the whole signal within the log-mel tolerances, and resampling piece by piece equals reading the
whole file. Tier 2 compares the words of every packet for both v4 models, every lookahead and both styles.

The converter has its own pytest suite: converting a tiny reference model and loading it back reproduces the
reference outputs.

## Tooling

- Swift 6 language mode with complete concurrency checking; upcoming features `ExistentialAny`,
  `InternalImportsByDefault` and `MemberImportVisibility`.
- Warnings are errors through `.treatAllWarnings(as: .error)` in the manifest. SwiftPM applies warning control only
  to root packages (SE-0480), so apps that depend on the library are not affected; `unsafeFlags` would make the
  package unusable as a versioned dependency.
- SwiftLint in strict mode, including `missing_docs`, and swift-format with documentation and safety rules; both
  run from `.pre-commit-config.yaml` locally and in CI. swift-format is the one in the Swift toolchain, 6.4.3 in
  CI (the `swift:6.4.3-noble` container) and Xcode 27's 6.4 locally; SwiftLint is pinned in `mise.toml` and in CI.
  Building the library needs Swift 6.2; only formatting needs 6.4.
- DocC builds from the symbol graph of the CI build with `docc convert --warnings-as-errors`, which catches broken
  symbol links; swift-docc-plugin is not a dependency, because every app would have to resolve it.

CI on GitHub Actions:

- `lint` on `ubuntu-latest` in the `swift:6.4.3-noble` container: pre-commit with every hook.
- `macos` on `macos-26`: a SwiftPM build, which applies warnings as errors and produces the DocC symbols; tier 1
  tests through `xcodebuild`, because MLX needs its Metal shaders even for arrays on the CPU device and only
  `xcodebuild` compiles them; DocC. `.build` and `DerivedData` are cached by the manifest and the resolved
  dependencies.
- `macos-lowest` on `macos-26`: tier 1 with mlx-swift pinned to the lower bound 0.31.3 by
  `.github/mlx-swift-lowest/Package.resolved`, on pushes to `main`, weekly and on manual dispatch. It is not part of
  `ci-ok`.
- `models` on `macos-26`: tier 2 tests on the published weights, downloaded through `ModelStore`, on pushes to
  `main` and on manual dispatch. It is not part of `ci-ok`.
- `tools` on `ubuntu-latest`: the Python tool tests with CPU-only PyTorch, then a fixture generation from the
  seeds pinned in `tools/`, uploaded as the `fixtures` artifact and compared with the pinned fixtures: tokens,
  frames and text must be identical, so fixtures generated on a Mac reproduce on Linux. Generated weights differ
  slightly between platforms, so the logit drift is measured on the pinned weights. From audio, PyTorch on Linux
  and on a Mac differ in decision logits by up to 1.3e-3, as MLX does, so the drift budget covers the heads only.

- `ci-ok` on `ubuntu-latest`: runs after the others whatever their outcome and fails unless every one succeeded.
  It is the single check to require for merging, because GitHub counts a skipped job as passing a required check.
  Branch protection needs a public repository or a paid plan, so it is enabled at launch.

Hosted macOS runners are scarce, so pull requests start one macOS job, and a new push to a pull request cancels
its previous run. Runs on `main` are never cancelled, so every commit on `main` gets a result. Only a completed
successful run on the head commit counts as green; a queued or cancelled run does not.

## Compatibility and versioning

- Semantic versioning from 0.1.0. Until 1.0 a minor release may break the API and says so in the changelog;
  patch releases never do. A change of pinned weights changes outputs and is a minor release.
- macOS 14 and Apple Silicon, the platforms CI builds. iOS 17 is added when CI builds it.
- Swift tools 6.2 (Xcode 26), the version Stenografista uses.
- mlx-swift `0.31.3..<0.34.0`: the lower bound is what Stenografista resolves today together with mlx-swift-lm
  3.31, the upper bound admits the current 0.33. CI tests the resolved upper version on every pull request and the
  lower bound in `macos-lowest`.

## Phases

1. This document, the API sketch, package skeleton, tooling, CI, LICENSE and NOTICE.
2. Golden fixture tool and test harness; mlx-swift enters the package.
3. v3 RNN-T at parity with word timestamps; VAD and long audio; v3 CTC and the E2E variants.
4. Weight converter with tests; converted weights published on Hugging Face and pinned in the catalog.
5. v4 CTC and RNN-T at parity with full context, then streaming.
6. Release 0.1.0, which Stenografista adopts.

## Open questions

- **Metal on hosted runners.** MLX creates its Metal device and loads its shader library even for arrays on the
  CPU device, so tier 1 needs a Metal device on GitHub's `macos-26` virtual machines. The `macos` job prints the
  device it finds; without one, tier 1 needs a self-hosted runner.
- **Compute precision of v4.** Float16 compute is not measured; v4 CTC is already sensitive to float32 rounding
  (see the model format section).
