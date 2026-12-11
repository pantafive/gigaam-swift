import GigaAM
import Testing

struct TranscriptTests {
    @Test
    func textJoinsNonEmptySegmentsWithSingleSpaces() {
        let transcript = Transcript(segments: [
            .init(text: "Привет.", start: 0, end: 1, words: []),
            .init(text: "", start: 2, end: 3, words: []),
            .init(text: "Как дела?", start: 4, end: 5, words: []),
        ])

        #expect(transcript.text == "Привет. Как дела?")
    }
}
