/// The form of the text a model produces.
public enum TranscriptStyle: Hashable, Sendable, CaseIterable {
    /// Text with punctuation, capitalization and numbers written as digits.
    ///
    /// The reference implementation calls this output `e2e`.
    case formatted

    /// Lowercase words without punctuation, with numbers spelled out as spoken.
    case raw
}
