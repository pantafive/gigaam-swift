public import AVFAudio
public import Foundation

/// Recognizes speech with one loaded GigaAM model.
///
/// A transcriber holds the model weights in memory and loads and runs them on its own serial queue, so long
/// recognitions do not occupy the threads of Swift's cooperative pool. Work on one transcriber is serialized
/// per segment: a recognition yields the queue between segments, so concurrent calls and streams on the same
/// transcriber interleave segment by segment instead of waiting for a whole recording. Create several
/// transcribers to recognize in parallel at the cost of loading the weights once per transcriber.
///
/// ```swift
/// let store = ModelStore.default
/// try await store.download(.v4RNNT)
/// let transcriber = try await Transcriber(model: .v4RNNT, store: store)
/// let transcript = try await transcriber.transcribe(contentsOf: recordingURL)
/// print(transcript.text)
/// ```
///
/// Audio of any length is accepted: the transcriber recognizes it in segments of at most 30 seconds, chosen as
/// ``Segmentation`` describes. Files are read segment by segment, so memory use does not grow with the length
/// of a recording.
///
/// Recognition checks for task cancellation between segments and throws an error with code
/// ``GigaAMError/Code/cancelled`` when the task is cancelled. A `progress` closure shows how far a long recording
/// has gone; hand its reports over to the main queue in order:
///
/// ```swift
/// let transcript = try await transcriber.transcribe(contentsOf: recordingURL) { progress in
///     DispatchQueue.main.async { viewModel.fractionCompleted = progress.fractionCompleted }
/// }
/// ```
public actor Transcriber {
    /// The text styles this transcriber can produce.
    nonisolated public let styles: Set<TranscriptStyle>

    /// The lookahead durations this transcriber supports in streaming recognition; empty when it cannot stream.
    nonisolated public let streamingLookaheads: [Duration]

    private let queue: DispatchSerialQueue
    private let recognizer: Recognizer

    /// The transcriber's own serial queue, on which it loads and runs the model.
    nonisolated public var unownedExecutor: UnownedSerialExecutor {
        queue.asUnownedSerialExecutor()
    }

    /// Loads a model that `store` has already downloaded.
    ///
    /// - Parameters:
    ///   - model: The model to load.
    ///   - store: The store that holds the model.
    ///   - language: The languages of the speech, for ``GigaAMModel/multilingualV2RNNT``: codes joined by `-`,
    ///     such as `"ru-en"` for Russian speech with English words, each weighing the same. `nil` detects the
    ///     language automatically, the default tag of the published model. The v3 and v4 models ignore it.
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/modelNotDownloaded`` when the store lacks the
    ///   model, ``GigaAMError/Code/invalidModel`` when its files are damaged, or
    ///   ``GigaAMError/Code/unsupportedLanguage`` when `language` has a code the model does not know.
    public init(model: GigaAMModel, store: ModelStore = .default, language: String? = nil) async throws(GigaAMError) {
        guard store.isDownloaded(model), let directory = store.url(of: model) else {
            throw GigaAMError(.modelNotDownloaded, "\(store.directory.path) does not hold \(model)")
        }
        try await self.init(contentsOf: directory, language: language)
    }

    /// Loads a model from a directory in the library's model format, such as a converted fine-tuned checkpoint.
    ///
    /// The directory holds the model's `gigaam.json` and `model.safetensors`, and the voice activity detector in
    /// the same format in its `vad` subdirectory, as `gigaam-convert` writes them.
    ///
    /// - Parameters:
    ///   - directory: The model directory.
    ///   - language: The languages of the speech, as for ``init(model:store:language:)``. `nil` uses the default
    ///     tag in the model's `gigaam.json`, automatic detection when it names none. Models without language
    ///     conditioning ignore it.
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/invalidModel`` when the directory does not hold
    ///   a model this library version can run, or ``GigaAMError/Code/unsupportedLanguage`` when `language` has a
    ///   code the model does not know.
    public init(contentsOf directory: URL, language: String? = nil) async throws(GigaAMError) {
        let queue = DispatchSerialQueue(label: "GigaAM.Transcriber")
        let loaded = await withCheckedContinuation { (continuation: CheckedContinuation<LoadResult, Never>) in
            queue.async {
                do throws(GigaAMError) {
                    let recognizer = try Recognizer(contentsOf: directory, language: language)
                    continuation.resume(returning: .success(LoadedRecognizer(recognizer)))
                } catch {
                    continuation.resume(returning: .failure(error))
                }
            }
        }
        let recognizer = try loaded.get().recognizer
        self.queue = queue
        self.recognizer = recognizer
        styles = Set(recognizer.model.heads.keys)
        streamingLookaheads = recognizer.model.manifest.streamingContexts
            .filter { StreamingSession.chunk(of: recognizer.model, context: $0) != nil }
            .map { .milliseconds($0.futureContextMs) }
    }

    /// Recognizes speech in an audio file of any length in a format that AVFoundation can read.
    ///
    /// - Parameters:
    ///   - url: The location of the audio file.
    ///   - style: The text style to produce; `nil` selects formatted text when the model has it.
    ///   - segmentation: How to split the audio into segments; by default one segment for audio of up to
    ///     30 seconds and pauses found by voice activity detection for longer audio.
    ///   - progress: Called on the transcriber's queue, which waits for it to return, each time the complete
    ///     share of the work grows; the last call reports 1 just before the transcript returns. No call follows
    ///     an error.
    /// - Returns: The recognized speech segments with timed words.
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/unreadableAudio`` when the file cannot be decoded,
    ///   or ``GigaAMError/Code/unsupportedStyle`` when the model cannot produce `style`.
    public func transcribe(
        contentsOf url: URL,
        style: TranscriptStyle? = nil,
        segmentation: Segmentation = .automatic(),
        progress: @escaping @Sendable (TranscriptionProgress) -> Void = { _ in },
    ) async throws(GigaAMError) -> Transcript {
        try await recognizer.transcribe(
            .file(url),
            style: resolve(style),
            segmentation: segmentation,
            progress: progress,
        )
    }

    /// Recognizes speech in a PCM buffer of any length, sample rate and channel count.
    ///
    /// The transcriber mixes channels down to mono and resamples to 16 kHz before recognition. The buffer is handed
    /// over to the transcriber, so pass a copy of a buffer that an object isolated to another actor, such as
    /// a `@MainActor` view model, keeps.
    ///
    /// - Parameters:
    ///   - buffer: The audio to recognize.
    ///   - style: The text style to produce; `nil` selects formatted text when the model has it.
    ///   - segmentation: How to split the audio into segments; by default one segment for audio of up to
    ///     30 seconds and pauses found by voice activity detection for longer audio.
    ///   - progress: Called on the transcriber's queue, which waits for it to return, each time the complete
    ///     share of the work grows; the last call reports 1 just before the transcript returns. No call follows
    ///     an error.
    /// - Returns: The recognized speech segments with timed words.
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/unreadableAudio`` when the buffer format cannot be
    ///   converted, or ``GigaAMError/Code/unsupportedStyle`` when the model cannot produce `style`.
    public func transcribe(
        _ buffer: sending AVAudioPCMBuffer,
        style: TranscriptStyle? = nil,
        segmentation: Segmentation = .automatic(),
        progress: @escaping @Sendable (TranscriptionProgress) -> Void = { _ in },
    ) async throws(GigaAMError) -> Transcript {
        try await recognizer.transcribe(
            .buffer(buffer),
            style: resolve(style),
            segmentation: segmentation,
            progress: progress,
        )
    }

    /// Recognizes speech in mono floating-point samples of any length.
    ///
    /// - Parameters:
    ///   - samples: Mono samples in the range `-1...1`.
    ///   - sampleRate: The sample rate of `samples` in hertz; the transcriber resamples to 16 kHz when it differs.
    ///   - style: The text style to produce; `nil` selects formatted text when the model has it.
    ///   - segmentation: How to split the audio into segments; by default one segment for audio of up to
    ///     30 seconds and pauses found by voice activity detection for longer audio.
    ///   - progress: Called on the transcriber's queue, which waits for it to return, each time the complete
    ///     share of the work grows; the last call reports 1 just before the transcript returns. No call follows
    ///     an error.
    /// - Returns: The recognized speech segments with timed words.
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/unreadableAudio`` when `sampleRate` is not a positive
    ///   finite number, or ``GigaAMError/Code/unsupportedStyle`` when the model cannot produce `style`.
    public func transcribe(
        samples: [Float],
        sampleRate: Double,
        style: TranscriptStyle? = nil,
        segmentation: Segmentation = .automatic(),
        progress: @escaping @Sendable (TranscriptionProgress) -> Void = { _ in },
    ) async throws(GigaAMError) -> Transcript {
        let input = AudioInput.samples(AudioInput.Samples(values: samples, sampleRate: sampleRate))
        return try await recognizer.transcribe(
            input,
            style: resolve(style),
            segmentation: segmentation,
            progress: progress,
        )
    }

    /// Starts streaming recognition of one live audio source with this transcriber's model.
    ///
    /// The stream shares the transcriber's weights and queue. Each call on the stream waits for one unit of work,
    /// a segment or a voice activity window, of every concurrent recognition on the same transcriber. For live
    /// captions that must not wait while files are recognized, make the stream from a second transcriber, which
    /// loads its own copy of the weights.
    ///
    /// - Parameters:
    ///   - lookahead: How much future audio the model waits for before it emits a word; one of
    ///     ``streamingLookaheads``. A longer lookahead delays words and improves accuracy.
    ///   - style: The text style to produce; `nil` selects formatted text when the model has it.
    /// - Returns: A stream that recognizes audio as it is appended.
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/unsupportedLookahead`` when the model cannot
    ///   stream with `lookahead`, or ``GigaAMError/Code/unsupportedStyle`` when it cannot produce `style`.
    public func makeStream(
        lookahead: Duration,
        style: TranscriptStyle? = nil,
    ) throws(GigaAMError) -> TranscriptionStream {
        let style = try resolve(style)
        guard streamingLookaheads.contains(lookahead),
            let context = recognizer.model.manifest.streamingContexts.first(where: {
                .milliseconds($0.futureContextMs) == lookahead
            })
        else {
            throw GigaAMError(.unsupportedLookahead, "The model cannot stream with a lookahead of \(lookahead)")
        }
        let session = try StreamingSession(model: recognizer.model, style: style, context: context)
        return TranscriptionStream(
            lookahead: lookahead,
            style: style,
            queue: queue,
            session: SessionHandOver(session: session),
        )
    }
}

extension Transcriber {
    /// The requested style, or formatted text when the model has it and raw text otherwise.
    private func resolve(_ style: TranscriptStyle?) throws(GigaAMError) -> TranscriptStyle {
        let style = style ?? (styles.contains(.formatted) ? .formatted : .raw)
        guard styles.contains(style) else {
            throw GigaAMError(.unsupportedStyle, "The model cannot produce \(style) text")
        }
        return style
    }
}

private typealias LoadResult = Result<LoadedRecognizer, GigaAMError>

/// Carries a recognizer from the queue that loads it to the transcriber that runs it on the same queue.
///
/// MLX arrays are not `Sendable`; this one hand-over is safe because nothing else holds the recognizer.
private struct LoadedRecognizer: @unchecked Sendable {
    let recognizer: Recognizer

    init(_ recognizer: Recognizer) {
        self.recognizer = recognizer
    }
}
