import Foundation
import MLX

/// One utterance of streaming recognition with one head, as the reference `GigaAMStreaming` runs it with word
/// timestamps: mono 16 kHz samples in, final words and the text after them out.
///
/// Features are computed for every complete window, the encoder runs on every complete chunk, and greedy decoding
/// continues across chunks. A word is final once a later word has started, so only the text after the last word
/// start may still change.
package struct StreamingSession {
    private let encoder: ZapformerEncoder
    private let head: RecognitionHead
    private let chunk: Int
    private let leftContext: Int
    private let window: AttentionWindow
    private let frameDuration: Double
    private var features: StreamingFeatures
    private var sampleCount = 0
    private var encoderState: ZapformerStreamState
    private var decoderState = DecoderState()
    /// Tokens of the words already published.
    private var publishedTokens = 0
    private var finished = false

    /// Tokens emitted so far in this utterance.
    package private(set) var tokens: [Int] = []
    /// The encoder frame of each token, counted from the start of the utterance.
    package private(set) var frames: [Int] = []

    /// A session for the head of `style` with the lookahead of `context`.
    ///
    /// - Throws: ``GigaAMError`` with code ``GigaAMError/Code/unsupportedLookahead`` when the model cannot stream
    ///   with `context`.
    package init(
        model: RecognitionModel,
        style: TranscriptStyle,
        context: StreamingContext,
    ) throws(GigaAMError) {
        guard case .zapformer(let encoder) = model.encoder, let head = model.heads[style],
            let chunk = Self.chunk(of: model, context: context), let window = encoder.attentionWindows[chunk]
        else {
            throw GigaAMError(
                .unsupportedLookahead,
                "The model cannot stream with a lookahead of \(context.futureContextMs) ms",
            )
        }
        self.features = StreamingFeatures(model.features)
        self.encoder = encoder
        self.head = head
        self.chunk = chunk
        self.window = window
        leftContext = context.leftContext
        frameDuration =
            Double(model.features.hopLength * ZapformerEncoder.subsampling)
            / Double(RecognitionModel.sampleRate)
        encoderState = encoder.makeStreamState(chunk: chunk, window: window, leftContext: leftContext)
    }

    /// The encoder frames per chunk with the lookahead of `context`, or `nil` when the model cannot stream with it.
    package static func chunk(of model: RecognitionModel, context: StreamingContext) -> Int? {
        guard case .zapformer(let encoder) = model.encoder else {
            return nil
        }
        let frameSamples = model.features.hopLength * ZapformerEncoder.subsampling
        let chunkSamples = context.futureContextMs * RecognitionModel.sampleRate / 1000
        guard chunkSamples.isMultiple(of: frameSamples), encoder.canStream(chunk: chunkSamples / frameSamples) else {
            return nil
        }
        return chunkSamples / frameSamples
    }

    /// Recognizes the next samples and returns the words that became final with them.
    ///
    /// After ``finish()`` the samples start a new utterance.
    package mutating func append(_ newSamples: [Float]) -> StreamingUpdate {
        if finished {
            reset()
        }
        sampleCount += newSamples.count
        decode(features.append(newSamples), final: false)
        return publish(final: false)
    }

    /// Recognizes the rest of the utterance and returns its remaining words; the next samples start a new one.
    ///
    /// Samples that do not fill a feature window are dropped, as the reference drops them. The tokens of the
    /// utterance stay readable until then.
    package mutating func finish() -> StreamingUpdate {
        if finished {
            reset()
        }
        decode(features.append([]), final: true)
        finished = true
        return publish(final: true)
    }

    /// Drops the utterance: the next samples start a new one.
    package mutating func reset() {
        features.reset()
        sampleCount = 0
        encoderState = encoder.makeStreamState(chunk: chunk, window: window, leftContext: leftContext)
        decoderState = DecoderState()
        publishedTokens = 0
        tokens = []
        frames = []
        finished = false
    }

    private mutating func decode(_ computed: MLXArray, final: Bool) {
        let encoded = encoder.stream(computed, state: &encoderState, final: final)
        guard encoded.dim(0) > 0 else {
            return
        }
        let decoded = head.decode(encoded, state: &decoderState)
        tokens += decoded.tokens
        frames += decoded.frames
    }

    /// The words after the published ones up to the last word start, or all of them at the end of the utterance.
    private mutating func publish(final: Bool) -> StreamingUpdate {
        // Published tokens end at a word start, so the next words start with the first unpublished token.
        let count = Swift.max(final ? tokens.count : completeTokenCount(), publishedTokens)
        var words = head.vocabulary.words(
            tokens: Array(tokens[publishedTokens..<count]),
            frames: Array(frames[publishedTokens..<count]),
            frameDuration: frameDuration,
        )
        publishedTokens = count
        if final {
            let duration = Double(sampleCount) / Double(RecognitionModel.sampleRate)
            words = words.map { Transcript.Word(text: $0.text, start: $0.start, end: Swift.min($0.end, duration)) }
        }
        let pending = final ? "" : head.vocabulary.text(Array(tokens[count...]))
        return StreamingUpdate(
            finalizedWords: words,
            pendingText: pending.trimmingCharacters(in: .whitespacesAndNewlines),
        )
    }

    /// The tokens before the last word start: through the last space character, or before the last piece that
    /// starts a word; none without a word start.
    private func completeTokenCount() -> Int {
        for index in tokens.indices.reversed() {
            let piece = head.vocabulary.pieces[tokens[index]]
            if piece == " " {
                return index + 1
            }
            if piece.hasPrefix("▁") {
                return index
            }
        }
        return 0
    }
}
