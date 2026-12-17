# Changelog

## 0.4.1

- No change to the library. The test models now copy every option of the published configurations except their
  sizes, so the tests run Multilingual's limit of three symbols per frame and the VAD's rotary base, and the
  streaming tests compare the encoder output of every stream with the reference.

## 0.4.0

- `Transcriber(model:store:language:)` and `Transcriber(contentsOf:language:)` take a language hint for GigaAM
  Multilingual, such as `"ru-en"`, in place of automatic detection. `nil`, the default, keeps automatic detection,
  the v3 and v4 models ignore the hint, and a code the model does not know throws the new `unsupportedLanguage`.
  Existing calls compile unchanged.

## 0.3.1

- Progress reaches 1 only when the transcript is ready. Before, ranges that ended in an empty range reported 1
  before recognizing it, and a cancellation could still follow.

## 0.3.0

- `GigaAMModel.multilingualV2RNNT`: GigaAM Multilingual v2 with RNN-T decoders, 21 languages detected
  automatically, formatted and raw text, streaming. It keeps English words inside Russian speech in Latin script
  more often than v4; it is a 1.6 GB download and needs about 5 GB of memory while recognizing.
- `transcribe` frees the MLX buffer cache after each segment, so long recordings no longer grow the process by the
  buffers of every segment. The MLX cache limit, which other MLX models in the app share, is unchanged.

## 0.2.0

- `transcribe` takes an optional `progress` closure that receives a growing `TranscriptionProgress` after each
  window of voice activity detection and each recognized segment, ending at exactly 1. Existing calls compile
  unchanged.

## 0.1.0

The first release: speech recognition with the GigaAM v3 and v4 models on Apple Silicon with MLX, with output
identical to the reference implementation.

- Six models: v4 RNN-T and CTC (Russian and English, formatted and raw text, streaming), v3 E2E RNN-T and CTC
  (Russian, formatted text), v3 RNN-T and CTC (Russian, raw text).
- Word timestamps, recordings of any length through the GigaAM voice activity detector, and streaming recognition
  of live audio with v4.
- `ModelStore` downloads the converted weights from Hugging Face at pinned revisions and checks every file by
  SHA-256.
