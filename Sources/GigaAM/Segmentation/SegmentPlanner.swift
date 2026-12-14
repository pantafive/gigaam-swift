import Foundation

/// Plans the segments of long audio from the voice activity detector's speech probabilities, as the reference
/// `segment_audio_file` does.
///
/// Speech is found with hysteresis, speech longer than a segment is cut where speech is least probable, pieces
/// separated by short pauses are merged and padded, and merged stretches longer than a segment are split in their
/// longest pause. The arithmetic, including its small epsilons, follows the reference so that boundaries match it.
/// With ``endsAtSpeech`` each segment then ends where its last speech ends.
package struct SegmentPlanner: Sendable {
    /// The duration of one probability step in seconds.
    package var stepDuration: Double
    /// The probability at which speech starts.
    package var threshold = 0.5
    /// The probability below which speech ends.
    package var negativeThreshold = 0.35
    /// Speech of this duration or shorter is dropped.
    package var minimumSpeechDuration = 0.1
    /// Silence shorter than this does not end speech.
    package var minimumSilenceDuration = 0.1
    /// Pieces of speech separated by this pause or a shorter one share a segment.
    package var mergeGap = 0.7
    /// The silence kept before and after each segment.
    package var padding = 0.2
    /// The longest segment.
    package var maximumDuration = RecognitionModel.longestSegment
    /// Whether each segment ends at the end of the last speech that starts in it rather than after its padding.
    ///
    /// GigaAM Multilingual cuts the last word before trailing silence, which the padding adds. A segment that ends
    /// inside speech, where an over-long stretch is cut, keeps its end.
    package var endsAtSpeech = false

    /// Creates a planner with the reference settings for probabilities `stepDuration` seconds apart.
    package init(stepDuration: Double) {
        self.stepDuration = stepDuration
    }

    /// The segments to recognize, in seconds from the start of the audio.
    ///
    /// - Parameters:
    ///   - probabilities: The speech probability of every step.
    ///   - duration: The duration of the audio in seconds.
    /// - Returns: Segments in time order, each at most ``maximumDuration`` long.
    package func segments(probabilities: [Float], duration: Double) -> [Range<Double>] {
        let probabilities = probabilities.map(Double.init)
        let inner = maximumDuration - max(2 * padding, mergeGap) - 1e-3
        let margin = 0.1 * maximumDuration
        let intervals = speech(probabilities, duration: duration)
        var pieces: [(start: Double, end: Double)] = []
        for (start, end) in intervals {
            let edges = [start] + cuts(start, end, probabilities: probabilities, limit: inner, margin: margin) + [end]
            for index in edges.indices.dropLast() {
                pieces.append((edges[index], edges[index + 1]))
            }
        }

        var groups: [(first: Int, last: Int)] = []
        for index in pieces.indices {
            if !groups.isEmpty, pieces[index].start - pieces[index - 1].end <= mergeGap + 1e-9 {
                groups[groups.count - 1].last = index
            } else {
                groups.append((index, index))
            }
        }

        var boundaries: [Range<Double>] = []
        for group in groups {
            var start = max(0, pieces[group.first].start - padding)
            let end = min(duration, pieces[group.last].end + padding)
            var next = group.first
            while end - start > maximumDuration + 1e-9 {
                guard let split = longestPause(in: pieces[next...group.last], from: start) else {
                    boundaries.append(start..<start + maximumDuration)
                    start += maximumDuration
                    continue
                }
                boundaries.append(start..<split.middle)
                start = split.middle
                next = split.after
            }
            boundaries.append(start..<end)
        }
        return endsAtSpeech ? boundaries.map { Self.ended($0, speech: intervals) } : boundaries
    }

    /// `segment` ended at the end of the last speech that starts before its end, when that is after its start.
    private static func ended(_ segment: Range<Double>, speech: [(start: Double, end: Double)]) -> Range<Double> {
        guard let last = speech.last(where: { $0.start < segment.upperBound }), last.end > segment.lowerBound else {
            return segment
        }
        return segment.lowerBound..<min(segment.upperBound, last.end)
    }

    /// Speech intervals in seconds, as the reference `speech_timestamps` finds them.
    private func speech(_ probabilities: [Double], duration: Double) -> [(start: Double, end: Double)] {
        let minimumSilenceSteps = Int((minimumSilenceDuration / stepDuration - 1e-9).rounded(.up))
        let stepsPerSecond = 1 / stepDuration
        var speech: [(start: Double, end: Double)] = []
        var triggered = false
        var start = 0
        var silenceStart: Int?
        for (step, probability) in probabilities.enumerated() {
            if probability >= threshold {
                silenceStart = nil
                if !triggered {
                    triggered = true
                    start = step
                }
                continue
            }
            guard probability < negativeThreshold, triggered else {
                continue
            }
            let end = silenceStart ?? step
            silenceStart = end
            if step - end + 1 < minimumSilenceSteps {
                continue
            }
            if Double(end - start) * stepDuration > minimumSpeechDuration {
                speech.append((Double(start) / stepsPerSecond, Double(end) / stepsPerSecond))
            }
            silenceStart = nil
            triggered = false
        }
        if triggered, duration - Double(start) / stepsPerSecond > minimumSpeechDuration {
            speech.append((Double(start) / stepsPerSecond, duration))
        }
        return speech
    }

    /// Times that split speech longer than `limit` into the fewest parts, each cut at the least probable step at
    /// least `margin` from the speech's edges, as the reference `_min_prob_cuts` chooses them.
    private func cuts(_ start: Double, _ end: Double, probabilities: [Double], limit: Double, margin: Double)
        -> [Double]
    {
        guard end - start > limit else {
            return []
        }
        let stepsPerSecond = 1 / stepDuration
        let ratio = ((end - start) / limit).rounded(.up)
        // A limit of zero, where the reference raises, or one so small that the parts outnumber the steps gives no
        // cuts; the split at the longest pause still bounds every segment.
        guard ratio.magnitude <= Double(probabilities.count + 1) else {
            return []
        }
        let parts = Int(ratio)
        let first = Int(((start + margin) * stepsPerSecond - 1e-9).rounded(.up))
        let last = min(Int(((end - margin) * stepsPerSecond - 1e-9).rounded(.up)), probabilities.count)
        var cut: Int?
        for step in max(first, 0)..<max(last, max(first, 0)) {
            let time = Double(step) / stepsPerSecond
            let before = Int(((time - start) / limit).rounded(.up))
            let after = Int(((end - time) / limit).rounded(.up))
            guard before + after == parts else {
                continue
            }
            if let best = cut, probabilities[best] <= probabilities[step] {
                continue
            }
            cut = step
        }
        guard let cut else {
            // A pause longer than the segment limit makes `limit` and `parts` negative; the reference's
            // `range(1, parts)` is then empty.
            return (1..<max(parts, 1)).map { start + (end - start) * Double($0) / Double(parts) }
        }
        let time = Double(cut) / stepsPerSecond
        let earlier = cuts(start, time, probabilities: probabilities, limit: limit, margin: margin)
        let later = cuts(time, end, probabilities: probabilities, limit: limit, margin: margin)
        return earlier + [time] + later
    }

    /// A pause between two pieces of speech, with the index of the piece after it.
    private struct Pause {
        let length: Double
        let middle: Double
        let after: Int
    }

    /// The longest pause between consecutive pieces whose middle lies within ``maximumDuration`` of `start`, with
    /// ties going to the later pause, as the reference's `max` over (length, middle, index) tuples does.
    private func longestPause(in pieces: ArraySlice<(start: Double, end: Double)>, from start: Double) -> Pause? {
        var best: Pause?
        for index in pieces.indices.dropLast() {
            let middle = (pieces[index].end + pieces[index + 1].start) / 2
            if middle - start > maximumDuration + 1e-9 {
                break
            }
            let length = pieces[index + 1].start - pieces[index].end
            if let best, (best.length, best.middle) > (length, middle) {
                continue
            }
            best = Pause(length: length, middle: middle, after: index + 1)
        }
        return best
    }
}
