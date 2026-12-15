/// A GigaAM speech recognition checkpoint that the library can download and run.
///
/// Pick a model by its static member, for example ``v4RNNT``, and pass it to
/// ``ModelStore/download(_:progress:)`` and ``Transcriber/init(model:store:language:)``.
/// New models appear as new static members in minor releases; existing identifiers never change meaning.
///
/// Version 4 models recognize Russian and English and produce both ``TranscriptStyle/formatted``
/// and ``TranscriptStyle/raw`` text from one pass. ``multilingualV2RNNT`` does the same for 21 languages, detected
/// automatically. Version 3 models recognize Russian, and each checkpoint produces one style.
public struct GigaAMModel: Hashable, Sendable, CaseIterable, CustomStringConvertible {
    /// The stable name of the model, such as `v4-rnnt`, suitable for storing in settings.
    public let identifier: String

    /// The text styles the model can produce.
    public let styles: Set<TranscriptStyle>

    /// The lookahead durations the model supports in streaming recognition; empty when the model cannot stream.
    public let streamingLookaheads: [Duration]

    private init(identifier: String, styles: Set<TranscriptStyle>, streamingLookaheads: [Duration] = []) {
        self.identifier = identifier
        self.styles = styles
        self.streamingLookaheads = streamingLookaheads
    }

    /// Finds the model with the given ``identifier``, or returns `nil` when this library version does not know it.
    public init?(identifier: String) {
        guard let model = Self.allCases.first(where: { $0.identifier == identifier }) else {
            return nil
        }
        self = model
    }

    /// The style a transcriber produces when the caller does not ask for one: formatted text when the model has it.
    public var defaultStyle: TranscriptStyle {
        styles.contains(.formatted) ? .formatted : .raw
    }

    /// The model identifier.
    public var description: String {
        identifier
    }

    /// Every model this library version supports.
    public static let allCases: [Self] = [
        .v3CTC, .v3RNNT, .v3E2ECTC, .v3E2ERNNT, .v4CTC, .v4RNNT, .multilingualV2RNNT,
    ]

    /// GigaAM v3 with a character CTC decoder; Russian, lowercase text without punctuation.
    public static let v3CTC = Self(identifier: "v3-ctc", styles: [.raw])

    /// GigaAM v3 with an RNN-T decoder; Russian, lowercase text without punctuation.
    public static let v3RNNT = Self(identifier: "v3-rnnt", styles: [.raw])

    /// GigaAM v3 end-to-end with a CTC decoder; Russian text with punctuation, casing and digits.
    public static let v3E2ECTC = Self(identifier: "v3-e2e-ctc", styles: [.formatted])

    /// GigaAM v3 end-to-end with an RNN-T decoder; Russian text with punctuation, casing and digits.
    public static let v3E2ERNNT = Self(identifier: "v3-e2e-rnnt", styles: [.formatted])

    /// GigaAM v4 with CTC decoders; Russian and English, both styles, streaming.
    public static let v4CTC = Self(
        identifier: "v4-ctc",
        styles: [.formatted, .raw],
        streamingLookaheads: v4StreamingLookaheads,
    )

    /// GigaAM v4 with RNN-T decoders; Russian and English, both styles, streaming.
    public static let v4RNNT = Self(
        identifier: "v4-rnnt",
        styles: [.formatted, .raw],
        streamingLookaheads: v4StreamingLookaheads,
    )

    /// GigaAM Multilingual v2 with RNN-T decoders; 21 languages detected automatically, both styles, streaming.
    ///
    /// Russian (`ru`), English (`en`), Kazakh (`kk`), Kyrgyz (`ky`), Uzbek (`uz`), Belarusian (`be`), French (`fr`),
    /// Spanish (`es`), Bashkir (`ba`), Georgian (`ka`), Armenian (`hy`), Romanian (`ro`), Turkmen (`tk`), Azerbaijani
    /// (`az`), Tajik (`tg`), German (`de`), Italian (`it`), Dutch (`nl`), Polish (`pl`), Portuguese (`pt`) and Tatar
    /// (`tt`); the codes name them in the `language` hint of ``Transcriber/init(model:store:language:)``. Keeps
    /// English words inside Russian speech in Latin script more often than v4. Three times the size of ``v4RNNT``: a
    /// 1.6 GB download and about 5 GB of memory while recognizing.
    public static let multilingualV2RNNT = Self(
        identifier: "multilingual-v2-rnnt",
        styles: [.formatted, .raw],
        streamingLookaheads: v4StreamingLookaheads,
    )

    /// The release this library version pins, or `nil` while the converted weights are not published.
    var release: ModelRelease? {
        ModelCatalog.releases[identifier]
    }

    private static let v4StreamingLookaheads: [Duration] = [.milliseconds(160), .milliseconds(320), .milliseconds(640)]
}
