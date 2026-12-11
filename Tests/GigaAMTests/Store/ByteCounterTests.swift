import Foundation
import Testing

@testable import GigaAM

struct ByteCounterTests {
    /// URLSession delivers a model in tens of thousands of chunks; the app's closure sees the first one, then at most
    /// one every 100 ms, and every forced report.
    @Test
    func reportsAreThrottled() {
        let log = Reports()
        let counter = ByteCounter(total: 10_001, report: log.record)

        for _ in 0..<10_000 {
            counter.add(1)
        }
        counter.add(1)
        counter.reportNow()

        #expect(log.values.count < 100, "\(log.values.count) reports")
        #expect(log.values.first == 1)
        #expect(log.values.last == 10_001)
    }
}

/// The completed byte counts a counter reported.
private final class Reports: @unchecked Sendable {
    private let lock = NSLock()
    private var reports: [Int64] = []

    var values: [Int64] {
        lock.withLock { reports }
    }

    func record(_ progress: DownloadProgress) {
        lock.withLock { reports.append(progress.completedBytes) }
    }
}
