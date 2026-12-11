import GigaAM
import Testing

struct SegmentationTests {
    @Test
    func pausesAreClampedToHalfTheSegmentLimit() {
        #expect(
            Segmentation.voiceActivity(maximumSegmentDuration: .seconds(1), minimumPauseDuration: .milliseconds(700))
                == .voiceActivity(maximumSegmentDuration: .seconds(1), minimumPauseDuration: .milliseconds(500))
        )
        #expect(
            Segmentation.voiceActivity(maximumSegmentDuration: .seconds(1), minimumPauseDuration: .milliseconds(400))
                != .voiceActivity(maximumSegmentDuration: .seconds(1), minimumPauseDuration: .milliseconds(500))
        )
        #expect(
            Segmentation.automatic(maximumSegmentDuration: .seconds(1), minimumPauseDuration: .seconds(5))
                == .automatic(maximumSegmentDuration: .seconds(1), minimumPauseDuration: .milliseconds(500))
        )
    }

    @Test
    func limitsAndPausesAreClampedToTheirRanges() {
        #expect(
            Segmentation.voiceActivity(maximumSegmentDuration: .seconds(60)) == .voiceActivity()
        )
        #expect(
            Segmentation.voiceActivity(maximumSegmentDuration: .zero, minimumPauseDuration: .seconds(-1))
                == .voiceActivity(maximumSegmentDuration: .seconds(1), minimumPauseDuration: .zero)
        )
    }
}
