public import AVFAudio
import Foundation

/// Recognizes speech from a live audio source as the audio arrives.
///
/// Create a stream with ``Transcriber/makeStream(lookahead:style:)``, feed it audio in pieces of any size,
/// and call ``finish()`` at the end of the utterance. Each call returns the words that became final since the
/// previous call. Final words never change; only ``StreamingUpdate/pendingText`` is replaced by later updates.
///
/// ```swift
/// let stream = try await transcriber.makeStream(lookahead: .milliseconds(320))
/// for await buffer in microphoneBuffers {
///     let update = try await stream.append(buffer)
///     captions.append(contentsOf: update.finalizedWords)
///     captions.pending = update.pendingText
/// }
/// captions.append(contentsOf: try await stream.finish().finalizedWords)
/// ```
///
/// Word times are seconds from the first sample appended after the stream was created or last finished.
///
/// Feed a stream from one task: calls from several tasks run in no fixed order, so their audio could be
/// recognized out of order. The last word before a pause stays in ``StreamingUpdate/pendingText`` until the next
/// word starts, so an app that knows the speaker stopped, for example from its own voice activity detection or
/// a button, calls ``finish()`` to publish it.
///
/// A stream runs on the queue of the ``Transcriber`` that made it.
public actor TranscriptionStream {
    /// How much future audio the model waits for before it emits a word.
    nonisolated public let lookahead: Duration

    /// The text style the stream produces.
    nonisolated public let style: TranscriptStyle

    private let queue: DispatchSerialQueue
    private var session: StreamingSession
    private let converter = StreamingAudioConverter()
    /// Converted samples that a cancelled call kept for the next one to recognize.
    private var unrecognized: [Float] = []

    /// The queue of the transcriber that made the stream.
    nonisolated public var unownedExecutor: UnownedSerialExecutor {
        queue.asUnownedSerialExecutor()
    }

    init(lookahead: Duration, style: TranscriptStyle, queue: DispatchSerialQueue, session: SessionHandOver) {
        self.lookahead = lookahead
        self.style = style
        self.queue = queue
        self.session = session.session
    }

    /// Feeds the next piece of audio in any sample rate and channel count.
    ///
    /// - Returns: The words that became final with this audio.
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/unreadableAudio`` when the buffer format cannot be
    ///   converted or differs from the format of the previous buffers of the utterance; the stream then keeps
    ///   nothing of the buffer and the utterance goes on. ``GigaAMError/Code/cancelled`` when the task is
    ///   cancelled; the stream then keeps the buffer, and the next call to `append` or ``finish()`` recognizes it.
    public func append(_ buffer: sending AVAudioPCMBuffer) throws(GigaAMError) -> StreamingUpdate {
        try recognize(try converter.append(buffer))
    }

    /// Feeds the next piece of audio as mono floating-point samples.
    ///
    /// - Parameters:
    ///   - samples: Mono samples in the range `-1...1`.
    ///   - sampleRate: The sample rate of `samples` in hertz, the same for every call until ``finish()``. Samples
    ///     count as one channel at `sampleRate`, so they may continue an utterance of one-channel buffers at that
    ///     rate fed to ``append(_:)``.
    /// - Returns: The words that became final with this audio.
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/unreadableAudio`` when `sampleRate` differs from the
    ///   rate of the previous samples of the utterance; the stream then keeps none of `samples` and the utterance
    ///   goes on. ``GigaAMError/Code/cancelled`` when the task is cancelled; the stream then keeps `samples`, and
    ///   the next call to `append` or ``finish()`` recognizes them.
    public func append(samples: [Float], sampleRate: Double) throws(GigaAMError) -> StreamingUpdate {
        try recognize(try converter.append(samples: samples, sampleRate: sampleRate))
    }

    /// Ends the utterance: recognizes the buffered audio, returns the remaining words and resets the stream.
    ///
    /// The next appended sample starts a new utterance with times counted from zero.
    ///
    /// - Returns: The words that remained after the last update.
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/cancelled`` when the task is cancelled; the stream is
    ///   reset either way.
    public func finish() throws(GigaAMError) -> StreamingUpdate {
        let tail: [Float]
        do throws(GigaAMError) {
            try checkCancellation()
            tail = try converter.finish()
        } catch {
            converter.reset()
            session.reset()
            unrecognized = []
            throw error
        }
        let flushed = session.append(unrecognized + tail)
        unrecognized = []
        let last = session.finish()
        return StreamingUpdate(finalizedWords: flushed.finalizedWords + last.finalizedWords, pendingText: "")
    }

    /// Recognizes `samples` after those a cancelled call kept, or keeps them too when the task is cancelled.
    private func recognize(_ samples: [Float]) throws(GigaAMError) -> StreamingUpdate {
        unrecognized += samples
        try checkCancellation()
        let update = session.append(unrecognized)
        unrecognized = []
        return update
    }

    private func checkCancellation() throws(GigaAMError) {
        if Task.isCancelled {
            throw GigaAMError(.cancelled, "The streaming recognition was cancelled")
        }
    }
}

/// Carries a streaming session from the transcriber that makes it to the stream that runs it on the same queue.
///
/// MLX arrays are not `Sendable`; the session shares only the transcriber's weights, which nothing changes, and
/// both actors run on one serial queue.
struct SessionHandOver: @unchecked Sendable {
    let session: StreamingSession
}

/// The progress of streaming recognition after one call to a ``TranscriptionStream``.
public struct StreamingUpdate: Hashable, Sendable {
    /// The words that became final since the previous update, in time order.
    public let finalizedWords: [Transcript.Word]

    /// The text recognized after the last final word: the start of a word that may continue.
    ///
    /// The next update replaces it. It is empty after ``TranscriptionStream/finish()``.
    public let pendingText: String

    /// Creates an update, for example to preview captions in tests of an app.
    public init(finalizedWords: [Transcript.Word], pendingText: String) {
        self.finalizedWords = finalizedWords
        self.pendingText = pendingText
    }
}
