import GigaAM
import Testing

/// SentencePiece decoding as `SentencePieceProcessor.decode` gives it for the v3 E2E RNN-T tokenizer.
struct VocabularyTests {
    static let pieces = ["<unk>", ".", ",", "▁", "е", "а", "с", "▁с", "и", "▁в"]
    let vocabulary = Vocabulary(kind: .sentencePiece, pieces: Self.pieces)

    @Test(arguments: [
        ([0], " ⁇ "),
        ([4, 0, 5], "е ⁇ а"),
        ([7, 0], "с ⁇ "),
        ([0, 7], " ⁇  с"),
        ([3], ""),
        ([3, 3], ""),
        ([3, 4], "е"),
        ([1, 7], ". с"),
        ([7, 3], "с "),
        ([3, 3, 6], "с"),
        ([5, 6, 7, 8, 9, 9], "ас си в в"),
    ])
    func textMatchesTheReference(tokens: [Int], text: String) {
        #expect(vocabulary.text(tokens) == text)
    }

    /// The v4 RNN-T raw tokenizer writes a space for its unknown piece.
    @Test(arguments: [
        ([0], " "),
        ([0, 7], "  с"),
        ([7, 0], "с "),
        ([7, 0, 0, 7], "с   с"),
    ])
    func unknownPieceTakesTheTokenizersSurface(tokens: [Int], text: String) {
        let vocabulary = Vocabulary(kind: .sentencePiece, pieces: Self.pieces, unknownSurface: " ")

        #expect(vocabulary.text(tokens) == text)
    }

    @Test
    func modelsKeepTheSurfaceOfTheirTokenizers() throws {
        let model = try RecognitionModel(contentsOf: try Fixtures.url("tiny/tiny-zapformer-rnnt/model"))
        let raw = try #require(model.heads[.raw]?.vocabulary)
        let formatted = try #require(model.heads[.formatted]?.vocabulary)
        let word = try #require(raw.pieces.firstIndex(of: "▁най"))

        // `SentencePieceProcessor.decode` of the same ids with each tokenizer.
        #expect(raw.text([0, word]) == "  най")
        #expect(raw.text([word, 0, 0, word]) == "най   най")
        #expect(formatted.text([0]) == " ⁇ ")
    }

    @Test
    func wordsStartAtPiecesWithTheWordMark() {
        let words = vocabulary.words(
            tokens: [7, 8, 2, 9, 5, 3, 4],
            frames: [0, 1, 1, 4, 5, 7, 9],
            frameDuration: 0.04,
        )

        let frame = 0.04
        let starts: [Double] = [0, 4 * frame, 7 * frame]
        let ends: [Double] = [2 * frame, 6 * frame, 10 * frame]
        #expect(words.map(\.text) == ["си,", "ва", "е"])
        #expect(words.map(\.start) == starts)
        #expect(words.map(\.end) == ends)
    }

    @Test
    func charactersSplitWordsAtSpaces() {
        let characters = Vocabulary(kind: .characters, pieces: [" ", "a", "b"])
        let words = characters.words(
            tokens: [0, 1, 2, 0, 0, 2],
            frames: [0, 1, 2, 3, 4, 6],
            frameDuration: 0.5,
            offset: 10,
        )

        #expect(characters.text([0, 1, 2, 0, 0, 2]) == " ab  b")
        #expect(
            words == [
                Transcript.Word(text: "ab", start: 10.5, end: 11.5), Transcript.Word(text: "b", start: 13, end: 13.5),
            ])
    }
}
