// AudioCapture v2: macOS native sidecar for OneTrueDutchie.
//
// Subcommands / modes:
//   --calendar-status           Check EventKit auth status without prompting (JSON stdout)
//   --calendar-request          Prompt for EventKit full access (JSON stdout)
//   --calendar-upcoming <mins>  List active/upcoming calendar events (JSON stdout, never prompts)
//   --mic-only <secs>           Mic-only 16 kHz mono Int16 LE PCM for voiceprint enrollment
//   --mic-only-stream           Continuous mic-only 16 kHz mono Int16 LE PCM stream (AVAudioEngine ONLY, zero SCK!)
//   (default capture)           System audio + optional mic -> 16 kHz Int16 LE PCM on stdout
//     --stereo                  2-ch interleaved Int16 LE ([mic, sys, ...])
//     --no-mic                  Skip microphone capture
//     --sck-mic                 Prefer macOS 15+ SCStream.captureMicrophone (shared clock, auto fallback)
//     --audio-only              Disable visual OCR stream completely (dummy 2x2 sink)
//     --ocr                     Enable allowlisted, diff-gated Apple Vision slide OCR
//     --ocr-allowlist a,b,c     Extra bundle-ID or window-title tokens for OCR allowlist
//     --archive <path>          Record dual-track AAC .m4a locally (0o600, TM-excluded)
//     --slides-dir <dir>        Directory for compressed JPEG slide thumbnails (0o600, TM-excluded)
//     --session-id <id>         Session identifier
//     --ctrl-stdin              Accept NDJSON control commands on stdin (no restart needed mid-call)
//
// Stderr protocol: `LOG ...`, `ERR ...`, `META:level ...`, `META:slide {...}`,
//                  `META:visual_state {...}`, `META:audio_clock {...}`, `META:archive_done {...}`.

import Foundation
import AVFoundation
import ScreenCaptureKit
import CoreMedia
import CoreVideo
import CoreImage
import ImageIO
import UniformTypeIdentifiers
import Vision
import EventKit

// ---------- logging ----------
let stderrLock = NSLock()
@inline(__always) func writeStderr(_ s: String) {
    guard let data = (s + "\n").data(using: .utf8) else { return }
    stderrLock.lock()
    FileHandle.standardError.write(data)
    stderrLock.unlock()
}
@inline(__always) func logLine(_ s: String) { writeStderr("LOG " + s) }
@inline(__always) func errLine(_ s: String) { writeStderr("ERR " + s) }
@inline(__always) func metaLine(_ s: String) { writeStderr(s) }
@inline(__always) func metaJSON(_ prefix: String, _ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj, options: []),
          let str = String(data: data, encoding: .utf8) else { return }
    writeStderr(prefix + " " + str)
}

func excludeFromBackup(_ url: URL) {
    var mutableURL = url
    var vals = URLResourceValues()
    vals.isExcludedFromBackup = true
    try? mutableURL.setResourceValues(vals)
}

func chmod600(_ path: String) {
    try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: path)
}

func chmod700(_ path: String) {
    try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: path)
}

// ---------- EventKit Calendar helper modes ----------
func extractMeetingURL(from event: EKEvent) -> String? {
    let patterns = [
        "https://[a-zA-Z0-9.-]*zoom\\.us/[^\\s\"'<>)]+",
        "https://teams\\.(?:microsoft|live)\\.com/[^\\s\"'<>)]+",
        "https://meet\\.google\\.com/[a-z0-9-]+",
        "https://[a-zA-Z0-9.-]*webex\\.com/[^\\s\"'<>)]+"
    ]
    var haystack = [String]()
    if let u = event.url?.absoluteString { haystack.append(u) }
    if let loc = event.location { haystack.append(loc) }
    if let notes = event.notes { haystack.append(notes) }
    let joined = haystack.joined(separator: "\n")
    for p in patterns {
        if let re = try? NSRegularExpression(pattern: p, options: [.caseInsensitive]) {
            let range = NSRange(joined.startIndex..<joined.endIndex, in: joined)
            if let m = re.firstMatch(in: joined, options: [], range: range),
               let r = Range(m.range, in: joined) {
                return String(joined[r])
            }
        }
    }
    return nil
}

func calendarAuthStatusString() -> String {
    let st = EKEventStore.authorizationStatus(for: .event)
    if #available(macOS 14.0, *) {
        switch st {
        case .fullAccess: return "authorized"
        case .writeOnly: return "denied"
        case .denied: return "denied"
        case .restricted: return "restricted"
        case .notDetermined: return "not_determined"
        @unknown default: return "not_determined"
        }
    } else {
        switch st {
        case .authorized: return "authorized"
        case .denied: return "denied"
        case .restricted: return "restricted"
        case .notDetermined: return "not_determined"
        default: return "not_determined"
        }
    }
}

func runCalendarStatus() -> Never {
    let payload: [String: Any] = ["status": calendarAuthStatusString()]
    let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{}".utf8)
    FileHandle.standardOutput.write(data)
    exit(0)
}

func runCalendarRequest() -> Never {
    let store = EKEventStore()
    let sem = DispatchSemaphore(value: 0)
    var grantedOut = false
    if #available(macOS 14.0, *) {
        store.requestFullAccessToEvents { granted, _ in
            grantedOut = granted
            sem.signal()
        }
    } else {
        store.requestAccess(to: .event) { granted, _ in
            grantedOut = granted
            sem.signal()
        }
    }
    _ = sem.wait(timeout: .now() + 55)
    let payload: [String: Any] = ["granted": grantedOut, "status": calendarAuthStatusString()]
    let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{}".utf8)
    FileHandle.standardOutput.write(data)
    exit(0)
}

func runCalendarUpcoming(windowMins: Int) -> Never {
    let status = calendarAuthStatusString()
    guard status == "authorized" else {
        FileHandle.standardOutput.write(Data("[]".utf8))
        exit(0)
    }
    let store = EKEventStore()
    let now = Date()
    let start = now.addingTimeInterval(-15 * 60)
    let end = now.addingTimeInterval(Double(max(5, windowMins)) * 60)
    let pred = store.predicateForEvents(withStart: start, end: end, calendars: nil)
    let events = store.events(matching: pred)
        .filter { !$0.isAllDay }
        .sorted { $0.startDate < $1.startDate }

    let fmt = ISO8601DateFormatter()
    fmt.formatOptions = [.withInternetDateTime]

    var out: [[String: Any]] = []
    for ev in events.prefix(20) {
        var attendees: [String] = []
        if let list = ev.attendees {
            for att in list {
                if att.isCurrentUser { continue }
                if let name = att.name?.trimmingCharacters(in: .whitespacesAndNewlines), !name.isEmpty {
                    attendees.append(name)
                }
            }
        }
        let notesHint: String? = ev.notes.flatMap { raw in
            let cleaned = raw
                .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if cleaned.isEmpty { return nil }
            return String(cleaned.prefix(160))
        }
        var item: [String: Any] = [
            "id": ev.eventIdentifier ?? UUID().uuidString,
            "title": ev.title ?? "Meeting",
            "starts_at": fmt.string(from: ev.startDate),
            "ends_at": fmt.string(from: ev.endDate),
            "attendees": attendees
        ]
        if let url = extractMeetingURL(from: ev) { item["meeting_url"] = url }
        if let nh = notesHint { item["notes_hint"] = nh }
        out.append(item)
    }
    let data = (try? JSONSerialization.data(withJSONObject: out)) ?? Data("[]".utf8)
    FileHandle.standardOutput.write(data)
    exit(0)
}

// ---------- CLI parsing ----------
let args = CommandLine.arguments

if args.contains("--calendar-status") {
    runCalendarStatus()
}
if args.contains("--calendar-request") {
    runCalendarRequest()
}
if let idx = args.firstIndex(of: "--calendar-upcoming") {
    let mins = (idx + 1 < args.count ? Int(args[idx + 1]) : nil) ?? 60
    runCalendarUpcoming(windowMins: mins)
}

func argValue(_ flag: String) -> String? {
    if let idx = args.firstIndex(of: flag), idx + 1 < args.count {
        return args[idx + 1]
    }
    return nil
}

let captureMic = !args.contains("--no-mic")
let stereoOutput = args.contains("--stereo")
let preferSckMic = args.contains("--sck-mic")
let initialAudioOnly = args.contains("--audio-only")
let initialOcrEnabled = args.contains("--ocr") && !initialAudioOnly
let ctrlStdinMode = args.contains("--ctrl-stdin")
let archivePathArg = argValue("--archive")
let slidesDirArg = argValue("--slides-dir")
let ocrAllowlistExtra: [String] = argValue("--ocr-allowlist")?
    .split(separator: ",")
    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
    .filter { !$0.isEmpty } ?? []
let micOnlySecs: Double? = argValue("--mic-only").flatMap { Double($0) ?? 5.0 }
let micOnlyStream: Bool = args.contains("--mic-only-stream")
let isMicOnlyMode: Bool = micOnlySecs != nil || micOnlyStream
let outputSampleRate: Double = 16_000

// ---------- mutable runtime state ----------
final class RuntimeFlags {
    static let shared = RuntimeFlags()
    private let lock = NSLock()
    private var _paused = false
    private var _micMuted = false
    private var _audioOnly = initialAudioOnly
    private var _ocrEnabled = initialOcrEnabled

    var paused: Bool { lock.lock(); defer { lock.unlock() }; return _paused }
    var micMuted: Bool { lock.lock(); defer { lock.unlock() }; return _micMuted }
    var audioOnly: Bool { lock.lock(); defer { lock.unlock() }; return _audioOnly }
    var ocrEnabled: Bool { lock.lock(); defer { lock.unlock() }; return _ocrEnabled }

    func setPaused(_ v: Bool) { lock.lock(); _paused = v; lock.unlock() }
    func setMicMuted(_ v: Bool) { lock.lock(); _micMuted = v; lock.unlock() }
    func setAudioOnly(_ v: Bool) {
        lock.lock()
        _audioOnly = v
        if v { _ocrEnabled = false }
        lock.unlock()
    }
    func setOcrEnabled(_ v: Bool) {
        lock.lock()
        _ocrEnabled = v && !_audioOnly
        lock.unlock()
    }
}

// ---------- output ----------
final class StdoutWriter {
    private let queue = DispatchQueue(label: "stdout.writer", qos: .userInteractive)
    private let handle = FileHandle.standardOutput
    func write(_ data: Data) {
        queue.async { [weak self] in
            guard let self = self else { return }
            do { try self.handle.write(contentsOf: data) }
            catch { errLine("stdout write failed: \(error)"); exit(3) }
        }
    }
    func flush() {
        queue.sync { try? self.handle.synchronize() }
    }
}
let stdoutWriter = StdoutWriter()

// ---------- shared mono conversion target ----------
let mono16kFormat: AVAudioFormat = AVAudioFormat(
    commonFormat: .pcmFormatInt16,
    sampleRate: outputSampleRate,
    channels: 1,
    interleaved: true
)!

// ---------- 80 Hz DC/rumble high-pass filter ----------
final class HighPassFilter {
    private let alpha: Float = 0.969
    private var prevIn: Float = 0
    private var prevOut: Float = 0

    func processInPlace(_ samples: inout [Int16], count: Int) {
        for i in 0..<count {
            let x = Float(samples[i])
            let y = alpha * (prevOut + x - prevIn)
            prevIn = x
            prevOut = y
            samples[i] = Int16(max(-32768.0, min(32767.0, y)))
        }
    }
}

// ---------- O(1) circular ring buffer ----------
final class RingBufferInt16 {
    private var storage: [Int16]
    private var head: Int = 0
    private var tail: Int = 0
    private(set) var count: Int = 0
    private let capacity: Int
    private var lastSample: Int16 = 0
    private var primed: Bool = false
    private var emptyTicks: Int = 0

    init(capacity: Int = 16_000) {
        self.capacity = capacity
        self.storage = [Int16](repeating: 0, count: capacity)
    }

    func push(_ ptr: UnsafePointer<Int16>, frames: Int) {
        guard frames > 0 else { return }
        if frames >= capacity {
            let start = frames - capacity
            for i in 0..<capacity { storage[i] = ptr[start + i] }
            head = 0; tail = 0; count = capacity; primed = true; emptyTicks = 0
            return
        }
        let maxLatency = 2560
        let overflow = (count + frames) - maxLatency
        if overflow > 0 {
            let drop = min(overflow, count)
            head = (head + drop) % capacity
            count -= drop
        }
        for i in 0..<frames {
            storage[tail] = ptr[i]
            tail = (tail + 1) % capacity
        }
        count += frames
        emptyTicks = 0
        if count >= 320 { primed = true }
    }

    func pop(into dest: inout [Int16], frames: Int) -> Int {
        guard primed && count > 0 else {
            for i in 0..<frames { dest[i] = 0 }
            lastSample = 0
            emptyTicks += 1
            if emptyTicks >= 3 { primed = false }
            return 0
        }
        emptyTicks = 0
        let n = min(count, frames)
        for i in 0..<n {
            dest[i] = storage[head]
            head = (head + 1) % capacity
        }
        count -= n
        if n > 0 { lastSample = dest[n - 1] }
        if n < frames {
            let fadeLen = min(32, frames - n)
            let startVal = Float(lastSample)
            for j in 0..<fadeLen {
                let gain = 1.0 - Float(j + 1) / Float(fadeLen)
                dest[n + j] = Int16(max(-32768.0, min(32767.0, startVal * gain)))
            }
            for j in (n + fadeLen)..<frames { dest[j] = 0 }
            lastSample = 0
        }
        return n
    }
}

// ---------- local dual-track AAC (.m4a) archive writer ----------
final class M4AArchiveWriter {
    private let finalURL: URL
    private let tmpURL: URL
    private let channels: Int
    private let queue = DispatchQueue(label: "archive.writer", qos: .utility)
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var formatDesc: CMAudioFormatDescription?
    private var totalFrames: Int64 = 0
    private var closed = false
    private var failed = false

    init?(path: String, stereo: Bool) {
        self.finalURL = URL(fileURLWithPath: path)
        self.tmpURL = URL(fileURLWithPath: path + ".tmp")
        self.channels = stereo ? 2 : 1

        let dirURL = finalURL.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
        chmod700(dirURL.path)
        excludeFromBackup(dirURL)
        try? FileManager.default.removeItem(at: tmpURL)

        var layout = AudioChannelLayout()
        layout.mChannelLayoutTag = stereo ? kAudioChannelLayoutTag_Stereo : kAudioChannelLayoutTag_Mono
        let layoutData = Data(bytes: &layout, count: MemoryLayout<AudioChannelLayout>.size)

        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: outputSampleRate,
            AVNumberOfChannelsKey: channels,
            AVEncoderBitRateKey: stereo ? 48_000 : 28_000,
            AVChannelLayoutKey: layoutData
        ]

        guard let aw = try? AVAssetWriter(outputURL: tmpURL, fileType: .m4a) else {
            errLine("archive: failed to create AVAssetWriter")
            return nil
        }
        let inp = AVAssetWriterInput(mediaType: .audio, outputSettings: settings)
        inp.expectsMediaDataInRealTime = true
        guard aw.canAdd(inp) else {
            errLine("archive: cannot add audio input")
            return nil
        }
        aw.add(inp)

        var asbd = AudioStreamBasicDescription(
            mSampleRate: outputSampleRate,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
            mBytesPerPacket: UInt32(channels * 2),
            mFramesPerPacket: 1,
            mBytesPerFrame: UInt32(channels * 2),
            mChannelsPerFrame: UInt32(channels),
            mBitsPerChannel: 16,
            mReserved: 0
        )
        var desc: CMAudioFormatDescription?
        let st = CMAudioFormatDescriptionCreate(
            allocator: kCFAllocatorDefault,
            asbd: &asbd,
            layoutSize: MemoryLayout<AudioChannelLayout>.size,
            layout: &layout,
            magicCookieSize: 0,
            magicCookie: nil,
            extensions: nil,
            formatDescriptionOut: &desc
        )
        guard st == noErr, let formatDesc = desc else {
            errLine("archive: CMAudioFormatDescriptionCreate failed (\(st))")
            return nil
        }

        aw.startWriting()
        aw.startSession(atSourceTime: .zero)
        self.writer = aw
        self.input = inp
        self.formatDesc = formatDesc
        logLine("archive: recording started (\(channels)ch AAC -> \(finalURL.lastPathComponent))")
    }

    var currentOffsetMs: Int64 {
        queue.sync { (totalFrames * 1000) / Int64(outputSampleRate) }
    }

    func append(samples: [Int16], frames: Int) {
        guard frames > 0 else { return }
        let copy = Array(samples.prefix(frames * channels))
        queue.async { [weak self] in
            guard let self = self, !self.closed, !self.failed,
                  let inp = self.input, let fmt = self.formatDesc,
                  let aw = self.writer, aw.status == .writing else { return }
            guard inp.isReadyForMoreMediaData else { return }

            let byteCount = copy.count * 2
            var blockBuf: CMBlockBuffer?
            let st1 = CMBlockBufferCreateWithMemoryBlock(
                allocator: kCFAllocatorDefault,
                memoryBlock: nil,
                blockLength: byteCount,
                blockAllocator: kCFAllocatorDefault,
                customBlockSource: nil,
                offsetToData: 0,
                dataLength: byteCount,
                flags: 0,
                blockBufferOut: &blockBuf
            )
            guard st1 == kCMBlockBufferNoErr, let bb = blockBuf else { return }
            let st2 = copy.withUnsafeBytes { rawPtr -> OSStatus in
                guard let base = rawPtr.baseAddress else { return -1 }
                return CMBlockBufferReplaceDataBytes(
                    with: base,
                    blockBuffer: bb,
                    offsetIntoDestination: 0,
                    dataLength: byteCount
                )
            }
            guard st2 == kCMBlockBufferNoErr else { return }

            var timing = CMSampleTimingInfo(
                duration: CMTime(value: 1, timescale: CMTimeScale(outputSampleRate)),
                presentationTimeStamp: CMTime(value: self.totalFrames, timescale: CMTimeScale(outputSampleRate)),
                decodeTimeStamp: .invalid
            )
            var sb: CMSampleBuffer?
            var sampleSize = self.channels * 2
            let st3 = CMSampleBufferCreateReady(
                allocator: kCFAllocatorDefault,
                dataBuffer: bb,
                formatDescription: fmt,
                sampleCount: frames,
                sampleTimingEntryCount: 1,
                sampleTimingArray: &timing,
                sampleSizeEntryCount: 1,
                sampleSizeArray: &sampleSize,
                sampleBufferOut: &sb
            )
            if st3 == noErr, let sb = sb {
                if inp.append(sb) {
                    self.totalFrames += Int64(frames)
                } else {
                    self.failed = true
                    errLine("archive: append failed (\(String(describing: aw.error)))")
                }
            }
        }
    }

    func finish() async {
        let shouldFinish: (AVAssetWriter, AVAssetWriterInput, Int64)? = queue.sync {
            if closed { return nil }
            closed = true
            guard let aw = writer, let inp = input else { return nil }
            return (aw, inp, totalFrames)
        }
        guard let (aw, inp, frames) = shouldFinish else { return }
        inp.markAsFinished()
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            final class OnceGate: @unchecked Sendable {
                private let lock = NSLock()
                private var done = false
                func fire(_ body: () -> Void) {
                    let shouldRun = lock.withLock {
                        if done { return false }
                        done = true
                        return true
                    }
                    if shouldRun { body() }
                }
            }
            let gate = OnceGate()
            aw.finishWriting {
                gate.fire { cont.resume() }
            }
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 1.9) {
                gate.fire { cont.resume() }
            }
        }

        if aw.status == .completed && FileManager.default.fileExists(atPath: tmpURL.path) {
            try? FileManager.default.removeItem(at: finalURL)
            do {
                try FileManager.default.moveItem(at: tmpURL, to: finalURL)
                chmod600(finalURL.path)
                excludeFromBackup(finalURL)
                let attrs = (try? FileManager.default.attributesOfItem(atPath: finalURL.path)) ?? [:]
                let size = (attrs[.size] as? NSNumber)?.uint64Value ?? 0
                let durMs = (frames * 1000) / Int64(outputSampleRate)
                metaJSON("META:archive_done", [
                    "path": finalURL.path,
                    "duration_ms": durMs,
                    "size_bytes": size,
                    "channels": channels
                ])
                logLine("archive: finalized \(durMs)ms (\(size) B)")
            } catch {
                errLine("archive: move failed: \(error)")
            }
        } else {
            errLine("archive: incomplete status=\(aw.status.rawValue) err=\(String(describing: aw.error))")
            try? FileManager.default.removeItem(at: tmpURL)
        }
    }
}

// ---------- glitch-free 40ms mixer / stereo framer ----------
final class Sink {
    static let shared = Sink()
    private let lock = NSLock()
    private let micRing = RingBufferInt16()
    private let sysRing = RingBufferInt16()
    private let micHPF = HighPassFilter()
    private var timer: DispatchSourceTimer?
    private var bytesSinceLog: Int = 0
    private var micPushesSinceLog: Int = 0
    private var sysPushesSinceLog: Int = 0
    private var lastLog: Date = Date()
    private var ticksSinceMeta: Int = 0
    private var smoothMicRms: Double = 0
    private var smoothSysRms: Double = 0
    private var totalEmittedFrames: Int = 0
    private var unpausedFrames: Int64 = 0
    var archiveWriter: M4AArchiveWriter?

    private let tickFrames = 640
    private var micScratch = [Int16](repeating: 0, count: 640)
    private var sysScratch = [Int16](repeating: 0, count: 640)
    private var monoOut = [Int16](repeating: 0, count: 640)
    private var stereoOut = [Int16](repeating: 0, count: 1280)

    var activeOffsetMs: Int64 {
        lock.lock()
        let f = unpausedFrames
        lock.unlock()
        return (f * 1000) / Int64(outputSampleRate)
    }

    func start() {
        let t = DispatchSource.makeTimerSource(
            queue: DispatchQueue(label: "sink.mixer", qos: .userInteractive))
        t.schedule(deadline: .now() + .milliseconds(40), repeating: .milliseconds(40), leeway: .milliseconds(2))
        t.setEventHandler { [weak self] in self?.tick() }
        t.resume()
        self.timer = t
    }

    func stopTimer() {
        timer?.cancel()
        timer = nil
    }

    func append(int16: UnsafePointer<Int16>, frames: Int, isMic: Bool) {
        guard frames > 0 else { return }
        lock.lock()
        if isMic {
            micRing.push(int16, frames: frames)
            micPushesSinceLog += 1
        } else {
            sysRing.push(int16, frames: frames)
            sysPushesSinceLog += 1
        }
        lock.unlock()
    }

    private func tick() {
        let frames = tickFrames
        var micCount = 0
        var sysCount = 0
        var micDepth = 0
        var sysDepth = 0
        var shouldLog = false
        var bytesForLog = 0
        var micPushes = 0
        var sysPushes = 0

        let paused = RuntimeFlags.shared.paused
        let muted = RuntimeFlags.shared.micMuted

        lock.lock()
        micCount = micRing.pop(into: &micScratch, frames: frames)
        sysCount = sysRing.pop(into: &sysScratch, frames: frames)
        micDepth = micRing.count
        sysDepth = sysRing.count

        if !paused && !isMicOnlyMode {
            unpausedFrames += Int64(frames)
        }

        let outBytes = (stereoOutput && !isMicOnlyMode) ? (frames * 4) : (frames * 2)
        bytesSinceLog += outBytes
        let now = Date()
        if now.timeIntervalSince(lastLog) >= 10.0 {
            shouldLog = true
            bytesForLog = bytesSinceLog
            micPushes = micPushesSinceLog
            sysPushes = sysPushesSinceLog
            bytesSinceLog = 0
            micPushesSinceLog = 0
            sysPushesSinceLog = 0
            lastLog = now
        }
        lock.unlock()

        if muted && !isMicOnlyMode {
            for i in 0..<frames { micScratch[i] = 0 }
        } else if micCount > 0 {
            micHPF.processInPlace(&micScratch, count: frames)
        }

        if let maxSecs = micOnlySecs {
            micScratch.withUnsafeBufferPointer { ptr in stdoutWriter.write(Data(buffer: ptr)) }
            totalEmittedFrames += frames
            if Double(totalEmittedFrames) / outputSampleRate >= maxSecs {
                stdoutWriter.flush()
                logLine("mic-only capture finished (\(maxSecs)s)")
                exit(0)
            }
        } else if micOnlyStream {
            if !paused {
                micScratch.withUnsafeBufferPointer { ptr in stdoutWriter.write(Data(buffer: ptr)) }
            }
        } else if stereoOutput {
            for i in 0..<frames {
                stereoOut[i * 2] = micScratch[i]
                stereoOut[i * 2 + 1] = sysScratch[i]
            }
            stereoOut.withUnsafeBufferPointer { ptr in stdoutWriter.write(Data(buffer: ptr)) }
            if !paused {
                archiveWriter?.append(samples: stereoOut, frames: frames)
            }
        } else {
            for i in 0..<frames {
                let s = Int32(micScratch[i]) + Int32(sysScratch[i])
                monoOut[i] = Int16(clamping: s)
            }
            monoOut.withUnsafeBufferPointer { ptr in stdoutWriter.write(Data(buffer: ptr)) }
            if !paused {
                archiveWriter?.append(samples: monoOut, frames: frames)
            }
        }

        let rawMic = muted ? 0.0 : rms(micScratch, count: micCount)
        let rawSys = rms(sysScratch, count: sysCount)
        smoothMicRms = rawMic > smoothMicRms ? (0.65 * rawMic + 0.35 * smoothMicRms) : (0.35 * rawMic + 0.65 * smoothMicRms)
        smoothSysRms = rawSys > smoothSysRms ? (0.65 * rawSys + 0.35 * smoothSysRms) : (0.35 * rawSys + 0.65 * smoothSysRms)

        ticksSinceMeta += 1
        if ticksSinceMeta >= 3 {
            ticksSinceMeta = 0
            metaLine("META:level mic=\(String(format: "%.4f", smoothMicRms)) sys=\(String(format: "%.4f", smoothSysRms))")
        }

        if shouldLog {
            logLine("stream (\(stereoOutput ? "stereo" : "mono")): \(bytesForLog) B/10s (cb mic=\(micPushes) sys=\(sysPushes) backlog mic=\(micDepth) sys=\(sysDepth))")
        }
    }
}

func rms(_ samples: [Int16], count: Int) -> Double {
    if count == 0 { return 0.0 }
    var acc: Double = 0
    for i in 0..<count {
        let v = Double(samples[i]) / 32768.0
        acc += v * v
    }
    return (acc / Double(count)).squareRoot()
}

// ---------- reusable audio converter ----------
final class StreamConverter {
    private var converter: AVAudioConverter?
    private var outBuffer: AVAudioPCMBuffer?
    private var outCapacity: AVAudioFrameCount = 0
    private let isMic: Bool

    init(isMic: Bool) { self.isMic = isMic }
    func reset() { converter = nil }

    func convertAndEmit(_ input: AVAudioPCMBuffer) {
        guard input.frameLength > 0 else { return }
        if converter == nil || !(converter!.inputFormat.isEqual(input.format)) {
            let conv = AVAudioConverter(from: input.format, to: mono16kFormat)
            conv?.sampleRateConverterQuality = AVAudioQuality.high.rawValue
            converter = conv
        }
        guard let conv = converter else { return }

        let ratio = mono16kFormat.sampleRate / input.format.sampleRate
        let needed = AVAudioFrameCount(Double(input.frameLength) * ratio + 512)
        if outBuffer == nil || needed > outCapacity {
            let newCap = max(needed, 2048)
            outBuffer = AVAudioPCMBuffer(pcmFormat: mono16kFormat, frameCapacity: newCap)
            outCapacity = newCap
        }
        guard let out = outBuffer else { return }
        out.frameLength = 0

        var fed = false
        var error: NSError?
        let status = conv.convert(to: out, error: &error) { _, statusPtr in
            if fed { statusPtr.pointee = .noDataNow; return nil }
            fed = true; statusPtr.pointee = .haveData; return input
        }
        if status == .error { return }
        if out.frameLength > 0, let p = out.int16ChannelData?[0] {
            Sink.shared.append(int16: p, frames: Int(out.frameLength), isMic: isMic)
        }
    }
}

func withPCMBuffer<R>(of sb: CMSampleBuffer, body: (AVAudioPCMBuffer?) -> R) -> R {
    guard let fmtDesc = CMSampleBufferGetFormatDescription(sb),
          let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(fmtDesc) else {
        return body(nil)
    }
    var asbd = asbdPtr.pointee
    guard let avFormat = AVAudioFormat(streamDescription: &asbd) else { return body(nil) }

    var sizeNeeded = 0
    var status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
        sb, bufferListSizeNeededOut: &sizeNeeded, bufferListOut: nil, bufferListSize: 0,
        blockBufferAllocator: nil, blockBufferMemoryAllocator: nil, flags: 0, blockBufferOut: nil
    )
    guard status == noErr, sizeNeeded > 0 else { return body(nil) }

    let raw = UnsafeMutableRawPointer.allocate(byteCount: sizeNeeded, alignment: 16)
    defer { raw.deallocate() }
    let ablPtr = raw.bindMemory(to: AudioBufferList.self, capacity: 1)

    var blockBuffer: CMBlockBuffer?
    status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
        sb, bufferListSizeNeededOut: nil, bufferListOut: ablPtr, bufferListSize: sizeNeeded,
        blockBufferAllocator: nil, blockBufferMemoryAllocator: nil,
        flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
        blockBufferOut: &blockBuffer
    )
    guard status == noErr, blockBuffer != nil else { return body(nil) }

    let pcm = AVAudioPCMBuffer(pcmFormat: avFormat, bufferListNoCopy: ablPtr, deallocator: nil)
    let result = body(pcm)
    _ = blockBuffer
    return result
}

// ---------- allowlisted diff-gated Apple Vision Slide OCR ----------
final class SlideOCRProcessor {
    private let q = DispatchQueue(label: "vision.ocr", qos: .utility)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let slidesDir: URL?
    private var lastLuma: [UInt8]?
    private var lastCaptureTime: TimeInterval = 0
    private var lastTextHash: String = ""
    private var lastVisualReason: String = ""
    private var lastVisualCapturing: Bool?
    private var busy = false

    private static let uiStopWords: Set<String> = [
        "mute", "unmute", "start video", "stop video", "share screen", "share", "leave",
        "end", "participants", "chat", "reactions", "more", "record", "captions",
        "raise hand", "security", "settings", "gallery", "speaker", "view", "audio",
        "video", "meeting", "zoom", "teams", "google meet", "present now", "you are",
        "recording", "microphone", "camera", "cancel", "close", "done", "save", "open",
        "menu", "file", "edit", "window", "help", "search", "notifications", "activity"
    ]

    init(slidesDirPath: String?) {
        if let p = slidesDirPath, !p.isEmpty {
            let url = URL(fileURLWithPath: p)
            try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            chmod700(url.path)
            excludeFromBackup(url)
            self.slidesDir = url
        } else {
            self.slidesDir = nil
        }
    }

    func emitVisualState(capturing: Bool, reason: String) {
        if lastVisualCapturing == capturing && lastVisualReason == reason { return }
        lastVisualCapturing = capturing
        lastVisualReason = reason
        metaJSON("META:visual_state", ["capturing": capturing, "reason": reason])
    }

    func handleVideoBuffer(_ sb: CMSampleBuffer, appBundle: String, windowTitle: String) {
        guard RuntimeFlags.shared.ocrEnabled,
              !RuntimeFlags.shared.audioOnly,
              !RuntimeFlags.shared.paused,
              let pixelBuf = CMSampleBufferGetImageBuffer(sb) else {
            return
        }
        let now = ProcessInfo.processInfo.systemUptime
        if now - lastCaptureTime < 4.5 { return }

        guard let luma = computeLuma32x18(pixelBuf) else { return }
        if let prev = lastLuma {
            let diff = meanAbsDiff(prev, luma)
            if diff < 0.035 { return }
        }
        lastLuma = luma

        q.async { [weak self] in
            guard let self = self, !self.busy else { return }
            self.busy = true
            defer { self.busy = false }

            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuf, options: [:])
            let req = VNRecognizeTextRequest()
            req.recognitionLevel = .accurate
            req.usesLanguageCorrection = true
            req.recognitionLanguages = ["en-US", "nl-NL"]
            do {
                try handler.perform([req])
            } catch {
                return
            }
            let obs = req.results ?? []
            let lines = obs.compactMap { $0.topCandidates(1).first?.string.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            let text = lines.joined(separator: "\n")
            guard text.count >= 24 else { return }

            let hash = Self.simpleHash(text)
            if hash == self.lastTextHash { return }
            self.lastTextHash = hash
            self.lastCaptureTime = ProcessInfo.processInfo.systemUptime

            let offsetMs = Sink.shared.activeOffsetMs
            let terms = Self.extractFilteredTerms(from: text)
            let thumbPath = self.saveThumbnail(pixelBuf, offsetMs: offsetMs, hash: hash) ?? ""

            metaJSON("META:slide", [
                "offset_ms": offsetMs,
                "app_bundle": appBundle,
                "window_title": windowTitle,
                "text": String(text.prefix(4000)),
                "terms": terms,
                "thumb_path": thumbPath,
                "hash": hash
            ])
        }
    }

    private func computeLuma32x18(_ pb: CVPixelBuffer) -> [UInt8]? {
        let w = 32, h = 18
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let width = CVPixelBufferGetWidth(pb)
        let height = CVPixelBufferGetHeight(pb)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        guard width > 0, height > 0 else { return nil }

        var out = [UInt8](repeating: 0, count: w * h)
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        let isBGRA = (fmt == kCVPixelFormatType_32BGRA)
        for gy in 0..<h {
            let py = min(height - 1, (gy * height) / h)
            let row = ptr + py * bpr
            for gx in 0..<w {
                let px = min(width - 1, (gx * width) / w)
                if isBGRA {
                    let b = Int(row[px * 4])
                    let g = Int(row[px * 4 + 1])
                    let r = Int(row[px * 4 + 2])
                    out[gy * w + gx] = UInt8((r * 77 + g * 150 + b * 29) >> 8)
                } else {
                    out[gy * w + gx] = row[px]
                }
            }
        }
        return out
    }

    private func meanAbsDiff(_ a: [UInt8], _ b: [UInt8]) -> Double {
        guard a.count == b.count, !a.isEmpty else { return 1.0 }
        var acc = 0
        for i in 0..<a.count { acc += abs(Int(a[i]) - Int(b[i])) }
        return Double(acc) / (Double(a.count) * 255.0)
    }

    private func saveThumbnail(_ pb: CVPixelBuffer, offsetMs: Int64, hash: String) -> String? {
        guard let dir = slidesDir else { return nil }
        let ci = CIImage(cvPixelBuffer: pb)
        let extent = ci.extent
        let maxW: CGFloat = 1280
        let scale = extent.width > maxW ? (maxW / extent.width) : 1.0
        let scaled = scale < 1.0 ? ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale)) : ci
        guard let cg = ciContext.createCGImage(scaled, from: scaled.extent) else { return nil }
        let fname = "\(offsetMs)_\(hash).jpg"
        let destURL = dir.appendingPathComponent(fname)
        guard let dest = CGImageDestinationCreateWithURL(
            destURL as CFURL, UTType.jpeg.identifier as CFString, 1, nil
        ) else { return nil }
        CGImageDestinationAddImage(dest, cg, [kCGImageDestinationLossyCompressionQuality: 0.70] as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        chmod600(destURL.path)
        excludeFromBackup(destURL)
        return destURL.path
    }

    private static func simpleHash(_ s: String) -> String {
        var h: UInt64 = 14695981039346656037
        for b in s.utf8 { h ^= UInt64(b); h = h &* 1099511628211 }
        return String(format: "%012llx", h & 0xffff_ffff_ffff)
    }

    private static func extractFilteredTerms(from text: String) -> [String] {
        let tokenRe = try? NSRegularExpression(pattern: "\\b[A-Za-z][A-Za-z0-9._-]{2,24}\\b")
        guard let re = tokenRe else { return [] }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        var counts: [String: Int] = [:]
        var canonical: [String: String] = [:]

        for m in re.matches(in: text, options: [], range: range) {
            guard let r = Range(m.range, in: text) else { continue }
            let tok = String(text[r])
            let low = tok.lowercased()
            if uiStopWords.contains(low) { continue }
            if low.hasPrefix("http") || low.contains(".com") || low.contains(".org") { continue }
            if tok.allSatisfy({ $0.isNumber || $0 == "." || $0 == "-" }) { continue }

            let isAcronym = tok.count >= 2 && tok.count <= 6 && tok == tok.uppercased() && tok.contains(where: { $0.isLetter })
            let hasInternalCap = tok.dropFirst().contains(where: { $0.isUppercase })
            let isTitleWord = tok.first?.isUppercase == true && tok.count >= 4

            if isAcronym || hasInternalCap || isTitleWord {
                counts[low, default: 0] += 1
                if canonical[low] == nil { canonical[low] = tok }
            }
        }
        return counts
            .filter { k, v in
                let c = canonical[k] ?? k
                let isStrong = (c == c.uppercased() && c.count >= 2) || c.dropFirst().contains(where: { $0.isUppercase })
                return isStrong || v >= 2
            }
            .sorted { $0.value > $1.value }
            .prefix(25)
            .compactMap { canonical[$0.key] }
    }
}

// ---------- system audio + optional shared-clock mic + isolated allowlisted OCR stream ----------
final class SystemAudioCapture: NSObject, SCStreamDelegate, SCStreamOutput, @unchecked Sendable {
    private var audioStream: SCStream?
    private var ocrStream: SCStream?
    private let sysConverter = StreamConverter(isMic: false)
    private let micConverter = StreamConverter(isMic: true)
    private let ocrProcessor: SlideOCRProcessor
    private let q = DispatchQueue(label: "sc.audio", qos: .userInteractive)
    private let micQ = DispatchQueue(label: "sc.mic", qos: .userInteractive)
    private let noopVideoQ = DispatchQueue(label: "sc.video.noop", qos: .background)
    private let videoQ = DispatchQueue(label: "sc.video.ocr", qos: .utility)
    private let controlQ = DispatchQueue(label: "sc.control")
    private var stopped = false
    private var restartTask: Task<Void, Never>?
    private var windowPollTimer: DispatchSourceTimer?
    private var activeWindowID: CGWindowID = 0
    private var activeAppBundle: String = ""
    private var activeWindowTitle: String = ""
    private var usingSckMic = false
    private var sawSckMicBuffer = false
    private var sckMicFallbackCallback: (() -> Void)?

    private static let nativeMeetingBundles: Set<String> = [
        "us.zoom.xos",
        "com.microsoft.teams",
        "com.microsoft.teams2",
        "com.cisco.webexmeetingsapp",
        "com.tinyspeck.slackmacgap",
        "com.hnc.Discord".lowercased()
    ]
    private static let browserBundles: Set<String> = [
        "com.google.chrome",
        "company.thebrowser.browser",
        "com.apple.safari",
        "com.brave.browser",
        "com.microsoft.edgemac",
        "org.mozilla.firefox"
    ]
    private static let meetingTitleTokens: [String] = [
        "meet - ", "google meet", "microsoft teams", "zoom meeting", "webex", "huddle", "keynote", "powerpoint"
    ]

    init(slidesDirPath: String?, onSckMicFallback: @escaping () -> Void) {
        self.ocrProcessor = SlideOCRProcessor(slidesDirPath: slidesDirPath)
        self.sckMicFallbackCallback = onSckMicFallback
    }

    func start(useSckMic: Bool) async throws {
        stopped = false
        sawSckMicBuffer = false
        try await startAudioStreamOnce(trySckMic: useSckMic)
        startWindowMonitor()
        refreshVisualConfigNow()
    }

    private func pickAllowlistedWindow(from content: SCShareableContent) -> SCWindow? {
        let ownPID = ProcessInfo.processInfo.processIdentifier
        for w in content.windows {
            guard let app = w.owningApplication, app.processID != ownPID else { continue }
            guard w.isOnScreen, w.frame.width >= 300, w.frame.height >= 200 else { continue }
            let bundle = app.bundleIdentifier.lowercased()
            let title = (w.title ?? "").lowercased()
            if Self.nativeMeetingBundles.contains(bundle) {
                return w
            }
            if !ocrAllowlistExtra.isEmpty && ocrAllowlistExtra.contains(where: { bundle.contains($0) || title.contains($0) }) {
                return w
            }
            if Self.browserBundles.contains(bundle) && Self.meetingTitleTokens.contains(where: { title.contains($0) }) {
                return w
            }
        }
        return nil
    }

    private func startAudioStreamOnce(trySckMic: Bool) async throws {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        guard let display = content.displays.first else {
            throw NSError(domain: "AudioCapture", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "no displays found"])
        }
        let ownPID = ProcessInfo.processInfo.processIdentifier
        let ownApps = content.applications.filter { $0.processID == ownPID }

        var attemptSckMic = false
        if #available(macOS 15.0, *) { attemptSckMic = trySckMic }

        // Primary audio stream ALWAYS spans the full display (excluding OneTrueDutchie)
        // so switching tabs/windows or stopping OCR never drops a single audio sample.
        let filter = SCContentFilter(display: display, excludingApplications: ownApps, exceptingWindows: [])
        let cfg = SCStreamConfiguration()
        cfg.capturesAudio = true
        cfg.excludesCurrentProcessAudio = true
        cfg.sampleRate = 48_000
        cfg.channelCount = 1
        cfg.width = 2
        cfg.height = 2
        cfg.minimumFrameInterval = CMTime(value: 10, timescale: 1)
        cfg.queueDepth = 3
        cfg.showsCursor = false
        if #available(macOS 15.0, *), attemptSckMic {
            cfg.captureMicrophone = true
        }

        do {
            let s = SCStream(filter: filter, configuration: cfg, delegate: self)
            try s.addStreamOutput(self, type: .audio, sampleHandlerQueue: q)
            try s.addStreamOutput(self, type: .screen, sampleHandlerQueue: noopVideoQ)
            if #available(macOS 15.0, *), attemptSckMic {
                try s.addStreamOutput(self, type: .microphone, sampleHandlerQueue: micQ)
            }
            try await s.startCapture()
            self.audioStream = s
            self.usingSckMic = attemptSckMic
            if attemptSckMic {
                logLine("system-audio: SCStream started with captureMicrophone (shared clock candidate)")
                controlQ.asyncAfter(deadline: .now() + 2.5) { [weak self] in
                    guard let self = self, !self.stopped, self.usingSckMic, !self.sawSckMicBuffer else { return }
                    logLine("audio-clock: no SCStream mic buffers within 2.5s — falling back to AVAudioEngine")
                    self.usingSckMic = false
                    metaJSON("META:audio_clock", ["mode": "avengine_fallback", "offset_ms": 0])
                    self.sckMicFallbackCallback?()
                }
            } else {
                logLine("system-audio: capture started (48kHz -> 16kHz)")
                metaJSON("META:audio_clock", ["mode": "avengine_fallback", "offset_ms": 0])
            }
        } catch {
            if attemptSckMic {
                errLine("SCStream captureMicrophone failed (\(error)); retrying audio-only + AVAudioEngine fallback")
                try await startAudioStreamOnce(trySckMic: false)
                self.sckMicFallbackCallback?()
                return
            }
            throw error
        }
    }

    private func stopOcrStream() async {
        activeWindowID = 0
        activeAppBundle = ""
        activeWindowTitle = ""
        if let s = ocrStream {
            ocrStream = nil
            try? await s.stopCapture()
        }
    }

    private func startOrRetargetOcrStream(targetWin: SCWindow) async {
        let filter = SCContentFilter(desktopIndependentWindow: targetWin)
        let cfg = SCStreamConfiguration()
        cfg.capturesAudio = false
        cfg.showsCursor = false
        let maxW = 1280.0
        let scale = targetWin.frame.width > maxW ? (maxW / targetWin.frame.width) : 1.0
        cfg.width = max(2, Int(targetWin.frame.width * scale))
        cfg.height = max(2, Int(targetWin.frame.height * scale))
        cfg.minimumFrameInterval = CMTime(value: 2, timescale: 1) // 0.5 FPS max
        cfg.queueDepth = 2

        if let existing = ocrStream {
            do {
                try await existing.updateContentFilter(filter)
                try await existing.updateConfiguration(cfg)
                activeWindowID = targetWin.windowID
                activeAppBundle = targetWin.owningApplication?.bundleIdentifier ?? ""
                activeWindowTitle = targetWin.title ?? ""
                ocrProcessor.emitVisualState(capturing: true, reason: "meeting_window")
                return
            } catch {
                await stopOcrStream()
            }
        }

        do {
            let s = SCStream(filter: filter, configuration: cfg, delegate: nil)
            try s.addStreamOutput(self, type: .screen, sampleHandlerQueue: videoQ)
            try await s.startCapture()
            self.ocrStream = s
            activeWindowID = targetWin.windowID
            activeAppBundle = targetWin.owningApplication?.bundleIdentifier ?? ""
            activeWindowTitle = targetWin.title ?? ""
            ocrProcessor.emitVisualState(capturing: true, reason: "meeting_window")
            logLine("ocr: window-scoped capture started (\(activeAppBundle))")
        } catch {
            errLine("ocr: failed to start window capture: \(error)")
            await stopOcrStream()
            ocrProcessor.emitVisualState(capturing: false, reason: "ocr_start_failed")
        }
    }

    /// Re-evaluate allowlisted meeting window every 5s without touching the audio stream.
    func refreshVisualConfigNow() {
        Task { [weak self] in
            await self?.refreshVisualConfig()
        }
    }

    private func startWindowMonitor() {
        windowPollTimer?.cancel()
        let t = DispatchSource.makeTimerSource(queue: controlQ)
        t.schedule(deadline: .now() + 5, repeating: 5)
        t.setEventHandler { [weak self] in
            guard let self = self, !self.stopped else { return }
            Task { await self.refreshVisualConfig() }
        }
        t.resume()
        windowPollTimer = t
    }

    private func refreshVisualConfig() async {
        guard !stopped else { return }
        let ocrOn = RuntimeFlags.shared.ocrEnabled && !RuntimeFlags.shared.audioOnly && !RuntimeFlags.shared.paused
        if !ocrOn {
            await stopOcrStream()
            let reason = RuntimeFlags.shared.audioOnly ? "audio_only"
                : (RuntimeFlags.shared.paused ? "paused" : "ocr_disabled")
            ocrProcessor.emitVisualState(capturing: false, reason: reason)
            return
        }
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            if let candidate = pickAllowlistedWindow(from: content) {
                let newTitle = candidate.title ?? ""
                if candidate.windowID != activeWindowID || ocrStream == nil {
                    await startOrRetargetOcrStream(targetWin: candidate)
                } else {
                    activeWindowTitle = newTitle
                }
            } else {
                await stopOcrStream()
                ocrProcessor.emitVisualState(capturing: false, reason: "no_meeting_window")
            }
        } catch {}
    }

    func stop() async {
        stopped = true
        windowPollTimer?.cancel()
        windowPollTimer = nil
        restartTask?.cancel()
        restartTask = nil
        await stopOcrStream()
        if let s = audioStream {
            audioStream = nil
            try? await s.stopCapture()
        }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sb: CMSampleBuffer, of type: SCStreamOutputType) {
        guard sb.isValid else { return }
        if type == .audio {
            withPCMBuffer(of: sb) { pcm in
                guard let pcm = pcm else { return }
                sysConverter.convertAndEmit(pcm)
            }
            return
        }
        if #available(macOS 15.0, *), type == .microphone {
            if usingSckMic {
                if !sawSckMicBuffer {
                    sawSckMicBuffer = true
                    metaJSON("META:audio_clock", ["mode": "sck_shared_clock", "offset_ms": 0])
                    logLine("audio-clock: SCStream shared-clock microphone active")
                }
                withPCMBuffer(of: sb) { pcm in
                    guard let pcm = pcm else { return }
                    micConverter.convertAndEmit(pcm)
                }
            }
            return
        }
        if type == .screen && stream === ocrStream && activeWindowID != 0 {
            ocrProcessor.handleVideoBuffer(sb, appBundle: activeAppBundle, windowTitle: activeWindowTitle)
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        guard stream === audioStream else { return }
        errLine("system-audio stopped: \(error)")
        controlQ.async { [weak self] in
            guard let self = self, !self.stopped else { return }
            self.restartTask?.cancel()
            self.restartTask = Task { [weak self] in await self?.recoverLoop() }
        }
    }

    private func recoverLoop() async {
        let delays: [UInt64] = [500, 1_000, 2_000, 4_000, 8_000, 12_000]
        for (idx, delayMs) in delays.enumerated() {
            if stopped || Task.isCancelled { return }
            logLine("system-audio: attempting recovery #\(idx + 1) in \(delayMs)ms")
            try? await Task.sleep(nanoseconds: delayMs * 1_000_000)
            if stopped || Task.isCancelled { return }
            if let old = audioStream { audioStream = nil; try? await old.stopCapture() }
            sysConverter.reset()
            do {
                try await startAudioStreamOnce(trySckMic: usingSckMic)
                logLine("system-audio: recovered cleanly")
                return
            } catch {
                errLine("system-audio recovery #\(idx + 1) failed: \(error)")
            }
        }
        errLine("system-audio: recovery exhausted")
    }
}

// ---------- microphone fallback (AVAudioEngine with route-change recovery) ----------
final class MicCapture {
    private var engine = AVAudioEngine()
    private let converter = StreamConverter(isMic: true)
    private var configObserver: NSObjectProtocol?
    private let restartQueue = DispatchQueue(label: "mic.restart")
    private var pendingRestart: DispatchWorkItem?
    private var started = false
    private var stopped = false

    func start() throws {
        if started && !stopped { return }
        stopped = false
        try installAndStart()
        started = true
        configObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: nil, queue: nil
        ) { [weak self] _ in self?.handleRouteChange() }
    }

    private func installAndStart() throws {
        let input = engine.inputNode
        let inFormat = input.outputFormat(forBus: 0)
        guard inFormat.sampleRate > 0, inFormat.channelCount > 0 else {
            throw NSError(domain: "Mic", code: 2, userInfo: [NSLocalizedDescriptionKey: "no input device"])
        }
        converter.reset()
        logLine("mic: installing tap sr=\(inFormat.sampleRate) ch=\(inFormat.channelCount)")
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: inFormat) { [weak self] buffer, _ in
            self?.converter.convertAndEmit(buffer)
        }
        engine.prepare()
        try engine.start()
        logLine("mic: capture started (running=\(engine.isRunning))")
    }

    private func handleRouteChange() {
        restartQueue.async { [weak self] in
            guard let self = self, !self.stopped else { return }
            self.pendingRestart?.cancel()
            let item = DispatchWorkItem { [weak self] in
                guard let self = self, !self.stopped else { return }
                logLine("mic: audio route changed, reinitializing engine")
                self.engine.inputNode.removeTap(onBus: 0)
                self.engine.stop()
                self.engine = AVAudioEngine()
                do { try self.installAndStart() }
                catch { errLine("mic: route recovery failed: \(error)") }
            }
            self.pendingRestart = item
            self.restartQueue.asyncAfter(deadline: .now() + 0.45, execute: item)
        }
    }

    func stop() {
        stopped = true
        started = false
        restartQueue.sync { pendingRestart?.cancel(); pendingRestart = nil }
        if let obs = configObserver {
            NotificationCenter.default.removeObserver(obs)
            configObserver = nil
        }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
    }
}

// ---------- supervisor ----------
final class Supervisor {
    lazy var sys = SystemAudioCapture(slidesDirPath: slidesDirArg) { [weak self] in
        self?.startMicFallback()
    }
    let mic = MicCapture()
    let micEnabled: Bool
    private var archiveWriter: M4AArchiveWriter?
    private var shuttingDown = false
    private let shutdownLock = NSLock()
    private var stdinBuf = Data()

    init(micEnabled: Bool) { self.micEnabled = micEnabled }

    private func startMicFallback() {
        guard micEnabled, !shuttingDown else { return }
        do { try mic.start() }
        catch { errLine("mic fallback failed: \(error)") }
    }

    func run() async {
        if micOnlySecs != nil {
            do { try mic.start() }
            catch { errLine("mic-only start failed: \(error)"); exit(11) }
            await waitForExit()
            return
        }
        if micOnlyStream {
            do { try mic.start() }
            catch { errLine("mic-only-stream start failed: \(error)"); exit(11) }
            logLine("mic-only-stream started (AVAudioEngine only, zero ScreenCaptureKit)")
            await waitForExit()
            return
        }

        if let ap = archivePathArg, !ap.isEmpty {
            let aw = M4AArchiveWriter(path: ap, stereo: stereoOutput)
            self.archiveWriter = aw
            Sink.shared.archiveWriter = aw
        }

        var useSckMic = false
        if #available(macOS 15.0, *) { useSckMic = micEnabled && preferSckMic }

        do {
            try await sys.start(useSckMic: useSckMic)
        } catch {
            errLine("system-audio start failed: \(error)")
            exit(10)
        }

        if micEnabled && !useSckMic {
            startMicFallback()
        }
        await waitForExit()
    }

    private func handleControlLine(_ line: String) {
        guard let data = line.data(using: .utf8),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let cmd = obj["cmd"] as? String else { return }
        switch cmd {
        case "set_visual_ocr":
            let en = (obj["enabled"] as? Bool) ?? false
            RuntimeFlags.shared.setOcrEnabled(en)
            sys.refreshVisualConfigNow()
        case "set_audio_only":
            let ao = (obj["audio_only"] as? Bool) ?? false
            RuntimeFlags.shared.setAudioOnly(ao)
            sys.refreshVisualConfigNow()
        case "set_paused":
            let p = (obj["paused"] as? Bool) ?? false
            RuntimeFlags.shared.setPaused(p)
        case "set_mic_muted":
            let m = (obj["muted"] as? Bool) ?? false
            RuntimeFlags.shared.setMicMuted(m)
        case "stop":
            Task { await self.shutdown(); exit(0) }
        default:
            break
        }
    }

    func waitForExit() async {
        signal(SIGTERM, SIG_IGN)
        signal(SIGINT, SIG_IGN)
        let term = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        let intr = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        term.setEventHandler { [weak self] in Task { await self?.shutdown(); exit(0) } }
        intr.setEventHandler { [weak self] in Task { await self?.shutdown(); exit(0) } }
        term.resume(); intr.resume()

        let stdinFd = FileHandle.standardInput.fileDescriptor
        let src = DispatchSource.makeReadSource(fileDescriptor: stdinFd, queue: .main)
        src.setEventHandler { [weak self] in
            var buf = [UInt8](repeating: 0, count: 1024)
            let n = read(stdinFd, &buf, buf.count)
            if n <= 0 {
                Task { await Supervisor.shared?.shutdown(); exit(0) }
                return
            }
            if ctrlStdinMode, let self = self {
                self.stdinBuf.append(contentsOf: buf[0..<n])
                while let nl = self.stdinBuf.firstIndex(of: 0x0A) {
                    let lineData = self.stdinBuf.subdata(in: 0..<nl)
                    self.stdinBuf.removeSubrange(0...nl)
                    if let line = String(data: lineData, encoding: .utf8) {
                        self.handleControlLine(line)
                    }
                }
            }
        }
        src.resume()

        try? await Task.sleep(nanoseconds: UInt64.max)
    }

    func shutdown() async {
        let alreadyShuttingDown = shutdownLock.withLock {
            if shuttingDown { return true }
            shuttingDown = true
            return false
        }
        if alreadyShuttingDown { return }

        Sink.shared.stopTimer()
        if micEnabled || isMicOnlyMode { mic.stop() }
        if !isMicOnlyMode { await sys.stop() }
        if let aw = archiveWriter {
            Sink.shared.archiveWriter = nil
            await aw.finish()
        }
        stdoutWriter.flush()
    }

    static var shared: Supervisor?
}

Sink.shared.start()

let sup = Supervisor(micEnabled: captureMic)
Supervisor.shared = sup

Task.detached { await sup.run() }
dispatchMain()
