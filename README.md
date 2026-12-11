# gigaam-swift

Speech recognition with the [GigaAM](https://github.com/salute-developers/GigaAM) models on Apple Silicon, in
Swift, built on [MLX](https://github.com/ml-explore/mlx-swift). Russian and English, word timestamps, recordings of
any length and streaming recognition of live audio, with output identical to the reference implementation.

> **Status:** in development, no release yet. The public API is a sketch; see [ARCHITECTURE.md](ARCHITECTURE.md).

## Usage

```swift
// Package.swift
.package(url: "https://github.com/pantafive/gigaam-swift", from: "0.1.0")
```

```swift
import GigaAM

let store = ModelStore.default
try await store.download(.v4RNNT) { progress in
    print(progress.fractionCompleted)
}
let transcriber = try await Transcriber(model: .v4RNNT, store: store)

let transcript = try await transcriber.transcribe(contentsOf: recordingURL)
print(transcript.text)
for word in transcript.words {
    print(word.start, word.end, word.text)
}
```

Live audio:

```swift
let stream = try await transcriber.makeStream(lookahead: .milliseconds(320))
let update = try await stream.append(buffer)
print(update.finalizedWords, update.pendingText)
```

## Models

| Model | Languages | Text | Streaming |
| --- | --- | --- | --- |
| `.v4RNNT`, `.v4CTC` | Russian, English | formatted and raw | yes |
| `.v3E2ERNNT`, `.v3E2ECTC` | Russian | formatted | no |
| `.v3RNNT`, `.v3CTC` | Russian | raw | no |

Formatted text has punctuation, capitalization and digits; raw text is lowercase words.

## Requirements

macOS 14 on Apple Silicon, Swift 6.2 (Xcode 26).

## License

MIT; see [LICENSE](LICENSE). The library ports code from GigaAM and gigaam-v3-mlx, both MIT; see [NOTICE](NOTICE).
The GigaAM weights are published by their authors under the MIT License.
