public import Foundation

/// The result of recognizing a recording: its speech segments with timed words.
///
/// Times are seconds from the start of the audio passed to the transcriber.
public struct Transcript: Hashable, Sendable, Codable {
    /// The recognized stretches of speech: in time order, or in the order of the ranges the caller passed with
    /// ``Segmentation/ranges(_:)``.
    ///
    /// Each segment is one stretch of audio that the transcriber recognized in a single pass, as chosen by
    /// ``Segmentation``. Silence between segments carries no text.
    public let segments: [Segment]

    /// Creates a transcript from segments.
    public init(segments: [Segment]) {
        self.segments = segments
    }

    /// The text of all segments joined with single spaces.
    public var text: String {
        segments.map(\.text).filter { !$0.isEmpty }.joined(separator: " ")
    }

    /// The words of all segments, segment by segment.
    public var words: [Word] {
        segments.flatMap(\.words)
    }

    /// A continuous stretch of speech.
    public struct Segment: Hashable, Sendable, Codable {
        /// The recognized text of the segment.
        public let text: String

        /// The time the segment starts, in seconds.
        public let start: TimeInterval

        /// The time the segment ends, in seconds.
        public let end: TimeInterval

        /// The words of the segment in time order.
        public let words: [Word]

        /// Creates a segment.
        public init(text: String, start: TimeInterval, end: TimeInterval, words: [Word]) {
            self.text = text
            self.start = start
            self.end = end
            self.words = words
        }
    }

    /// A recognized word with the time span in which the model emitted it.
    ///
    /// In ``TranscriptStyle/formatted`` text a word carries its punctuation, for example `"Привет,"`.
    /// Times have the resolution of one encoder frame, about 40 milliseconds.
    public struct Word: Hashable, Sendable, Codable {
        /// The text of the word.
        public let text: String

        /// The time the word starts, in seconds.
        public let start: TimeInterval

        /// The time the word ends, in seconds.
        public let end: TimeInterval

        /// Creates a word.
        public init(text: String, start: TimeInterval, end: TimeInterval) {
            self.text = text
            self.start = start
            self.end = end
        }
    }
}
