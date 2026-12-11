package import Foundation

/// The text of each token of a head, and how tokens form text and words.
package struct Vocabulary: Sendable {
    private static let wordStart: Character = "▁"
    private static let unknownPiece = "<unk>"
    /// What `SentencePieceProcessor.decode` writes for the unknown piece unless the tokenizer sets its own surface.
    private static let defaultUnknownSurface = " ⁇ "

    package let kind: Kind
    package let pieces: [String]
    private let unknownSurface: String

    /// A vocabulary whose SentencePiece tokenizer writes `unknownSurface` for its unknown piece, ` ⁇ ` by default.
    package init(kind: Kind, pieces: [String], unknownSurface: String? = nil) {
        self.kind = kind
        self.pieces = pieces
        self.unknownSurface = unknownSurface ?? Self.defaultUnknownSurface
    }

    /// The text of tokens, as the reference tokenizer decodes them.
    ///
    /// Characters are joined. SentencePiece pieces are joined with `▁` read as a space, spaces before the first
    /// visible character dropped and the unknown piece written as the tokenizer's surface for it, as
    /// `SentencePieceProcessor.decode` does.
    package func text(_ tokens: [Int]) -> String {
        guard kind == .sentencePiece else {
            return tokens.map { pieces[$0] }.joined()
        }
        var text = ""
        for token in tokens {
            let piece = pieces[token]
            if piece == Self.unknownPiece {
                text += unknownSurface
                continue
            }
            let spaced = piece.replacingOccurrences(of: String(Self.wordStart), with: " ")
            text += text.isEmpty ? String(spaced.drop { $0 == " " }) : spaced
        }
        return text
    }

    /// Words with times, as the reference `frames_to_words` groups them.
    ///
    /// A word starts at a piece that begins with `▁` or after a space character. It starts at the frame of its first
    /// token and ends one frame after its last token.
    ///
    /// - Parameters:
    ///   - tokens: Token ids in emission order.
    ///   - frames: The encoder frame of each token.
    ///   - frameDuration: Seconds per encoder frame.
    ///   - offset: Seconds added to every time.
    /// - Returns: The words in emission order.
    package func words(
        tokens: [Int],
        frames: [Int],
        frameDuration: Double,
        offset: TimeInterval = 0,
    ) -> [Transcript.Word] {
        var words: [Transcript.Word] = []
        var text = ""
        var wordFrames: [Int] = []

        func commit() {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if let first = wordFrames.first, let last = wordFrames.last, !trimmed.isEmpty {
                words.append(
                    Transcript.Word(
                        text: trimmed,
                        start: Double(first) * frameDuration + offset,
                        end: Double(last + 1) * frameDuration + offset,
                    )
                )
            }
            text = ""
            wordFrames = []
        }

        for (token, frame) in zip(tokens, frames) {
            var piece = Substring(pieces[token])
            if piece.first == Self.wordStart {
                commit()
                piece = piece.dropFirst()
            } else if piece == " " {
                commit()
                continue
            }
            text += piece
            wordFrames.append(frame)
        }
        commit()
        return words
    }

    /// How a head's tokens map to text.
    package enum Kind: String, Decodable, Sendable {
        /// One character per token.
        case characters
        /// SentencePiece pieces, where `▁` marks the start of a word.
        case sentencePiece = "sentencepiece"
    }
}
