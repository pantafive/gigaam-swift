# Changelog

## Unreleased

- GigaAM Multilingual ends each segment found by voice activity detection where its speech ends, not after the
  detector's padding, which keeps the last word before a pause that the model dropped. The v3 and v4 models keep the
  reference segments and output.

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
