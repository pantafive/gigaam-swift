# Changelog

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
