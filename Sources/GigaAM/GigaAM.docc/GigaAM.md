# ``GigaAM``

Recognize Russian, English and 19 more languages on Apple Silicon with the GigaAM models.

## Overview

GigaAM is a family of open speech recognition models by SaluteDevices. This library runs them on the GPU of
Apple Silicon Macs through MLX, with no Python and no network access after the model download.

```swift
import GigaAM

let store = ModelStore.default
try await store.download(.v4RNNT)
let transcriber = try await Transcriber(model: .v4RNNT, store: store)
let transcript = try await transcriber.transcribe(contentsOf: recordingURL)
for word in transcript.words {
    print(word.start, word.end, word.text)
}
```

## Topics

### Choosing a model

- ``GigaAMModel``
- ``TranscriptStyle``
- ``ModelStore``
- ``DownloadProgress``

### Recognizing recordings

- ``Transcriber``
- ``Segmentation``
- ``Transcript``
- ``TranscriptionProgress``

### Recognizing live audio

- ``TranscriptionStream``
- ``StreamingUpdate``

### Handling errors

- ``GigaAMError``
