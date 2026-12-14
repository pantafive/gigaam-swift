import Foundation
import Testing

@testable import GigaAM

/// A segmentation case from `segmentation.json`: probabilities on the VAD grid, the reference boundaries and the
/// boundaries ended at speech by the fixture tool.
struct SegmentationCase: Decodable, CustomTestStringConvertible {
    struct Settings: Decodable {
        let strictLimitDuration: Double?
        let mergeGap: Double?
        let pad: Double?
    }

    let name: String
    let duration: Double
    let settings: Settings
    let probabilities: [Float]
    let boundaries: [[Double]]
    let endedBoundaries: [[Double]]

    var testDescription: String { name }

    static let all: [Self] = {
        struct File: Decodable {
            let stepSeconds: Double
            let cases: [SegmentationCase]
        }
        do {
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            let data = try Data(contentsOf: Fixtures.url("segmentation.json"))
            return try decoder.decode(File.self, from: data).cases
        } catch {
            Issue.record(error, "Cannot read segmentation.json")
            return []
        }
    }()

    var planner: SegmentPlanner {
        var planner = SegmentPlanner(stepDuration: 0.04)
        planner.maximumDuration = settings.strictLimitDuration ?? planner.maximumDuration
        planner.mergeGap = settings.mergeGap ?? planner.mergeGap
        planner.padding = settings.pad ?? planner.padding
        return planner
    }
}

struct SegmentPlannerTests {
    @Test(arguments: SegmentationCase.all)
    func plansTheReferenceBoundaries(_ example: SegmentationCase) {
        let segments = example.planner.segments(probabilities: example.probabilities, duration: example.duration)

        expectBoundaries(segments, example.boundaries)
    }

    @Test(arguments: SegmentationCase.all)
    func endsSegmentsAtSpeechLikeTheFixtureTool(_ example: SegmentationCase) {
        var planner = example.planner
        planner.endsAtSpeech = true
        let segments = planner.segments(probabilities: example.probabilities, duration: example.duration)

        expectBoundaries(segments, example.endedBoundaries)
    }

    @Test
    func pausesAsLongAsTheSegmentLimitStillGiveShortSegments() {
        var planner = SegmentPlanner(stepDuration: 0.04)
        planner.maximumDuration = 1
        planner.mergeGap = 0.5
        let probabilities = [Float](repeating: 0.9, count: 250)

        let segments = planner.segments(probabilities: probabilities, duration: 10)

        #expect(segments.first?.lowerBound == 0)
        #expect(segments.last?.upperBound == 10)
        #expect(segments.allSatisfy { $0.upperBound - $0.lowerBound <= 1 + 1e-9 })
        #expect(zip(segments, segments.dropFirst()).allSatisfy { $0.upperBound == $1.lowerBound })
    }

    /// An inner limit of about 1e-18 would cut a second of speech into 1e18 parts, and one of zero makes the reference
    /// raise; the planner skips such cuts and splits at the segment limit instead.
    @Test
    func aVanishingInnerLimitStillBoundsSegments() {
        var planner = SegmentPlanner(stepDuration: 0.04)
        planner.maximumDuration = 0.25
        planner.mergeGap = 0.249
        planner.padding = 0
        let probabilities = [Float](repeating: 0.9, count: 25)

        let segments = planner.segments(probabilities: probabilities, duration: 1)

        #expect(segments.first?.lowerBound == 0)
        #expect(segments.last?.upperBound == 1)
        #expect(segments.allSatisfy { $0.upperBound - $0.lowerBound <= 0.25 + 1e-9 })
    }

    @Test
    func noProbabilitiesPlanNoSegments() {
        #expect(SegmentPlanner(stepDuration: 0.04).segments(probabilities: [], duration: 0.01).isEmpty)
    }
}

/// Expects `segments` to be `expected`, pairs of start and end in seconds, within the fixture rounding.
func expectBoundaries(_ segments: [Range<Double>], _ expected: [[Double]]) {
    #expect(segments.count == expected.count)
    for (segment, bounds) in zip(segments, expected) {
        #expect(abs(segment.lowerBound - bounds[0]) < 1e-6, "start \(segment) vs \(bounds)")
        #expect(abs(segment.upperBound - bounds[1]) < 1e-6, "end \(segment) vs \(bounds)")
    }
}
