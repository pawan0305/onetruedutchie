// AudioCapture: macOS sidecar that captures system audio via ScreenCaptureKit
// and (optionally) microphone via AVAudioEngine, downsamples cleanly to 16 kHz
// Int16 LE PCM, and streams raw bytes to stdout.
//
// Modes:
//   (default)           16 kHz mono Int16 LE (sample-aligned mic + sys mix)
//   --stereo            16 kHz 2-channel interleaved Int16 LE ([mic, sys, ...])
//                       Keeps local voice (ch0) separate from remote call audio (ch1)
//                       for accurate echo suppression & speaker fingerprinting.
//   --no-mic            Skip microphone capture (system audio only).
//   --mic-only <secs>   Capture microphone only for <secs> seconds (16 kHz mono Int16)
//                       and exit cleanly (used for 5-second voiceprint enrollment).
//
// Status lines and errors are written to stderr as `LOG ...`, `ERR ...`, and `META:...`.

import Foundation
import AVFoundation
import ScreenCaptureKit
import CoreMedia

// ---------- logging ----------
@inline(__always) func logLine(_ s: String) {
    FileHandle.standardError.write(("LOG " + s + "\n").data(using: .utf8) ?? Data())
}
@inline(__always) func errLine(_ s: String) {
    FileHandle.standardError.write(("ERR " + s + "\n").data(using: .utf8) ?? Data())
}
@inline(__always) func metaLine(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8) ?? Data())
}

// ---------- CLI args ----------
let args = CommandLine.arguments
let captureMic = !args.contains("--no-mic")
let stereoOutput = args.contains("--stereo")
let micOnlySecs: Double? = {
    if let idx = args.firstIndex(of: "--mic-only"), idx + 1 < args.count {
        return Double(args[idx + 1]) ?? 5.0
    }
    return nil
}()
let outputSampleRate: Double = 16_000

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
        queue.sync {
            try? self.handle.synchronize()
        }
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

// ---------- 80 Hz DC/rumble high-pass filter (for mic) ----------
final class HighPassFilter {
    private let alpha: Float = 0.969  // fc ≈ 80 Hz at 16 kHz
    private var prevIn: Float = 0
    private var prevOut: Float = 0

    func processInPlace(_ samples: inout [Int16], count: Int) {
        for i in 0..<count {
            let x = Float(samples[i])
            let y = alpha * (prevOut + x - prevIn)
            prevIn = x
            prevOut = y
            let clamped = max(-32768.0, min(32767.0, y))
            samples[i] = Int16(clamped)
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
            for i in 0..<capacity {
                storage[i] = ptr[start + i]
            }
            head = 0
            tail = 0
            count = capacity
            primed = true
            emptyTicks = 0
            return
        }
        // Keep max backlog tight (~160ms = 2560 samples) to minimize latency & clock drift.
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
        // Prime cleanly at 320 frames (20ms) instead of 640 so jitter never causes 40ms silence holes.
        if count >= 320 {
            primed = true
        }
    }

    /// Pop up to `frames` samples into `dest`. If slightly short (transient jitter),
    /// applies a smooth 32-sample fade-out from the last valid sample instead of an
    /// abrupt zero step that creates audible clicks/pops in STT. Only drops out of
    /// primed state after 3 consecutive fully-empty ticks (real stream interruption).
    func pop(into dest: inout [Int16], frames: Int) -> Int {
        guard primed && count > 0 else {
            for i in 0..<frames { dest[i] = 0 }
            lastSample = 0
            emptyTicks += 1
            if emptyTicks >= 3 {
                primed = false
            }
            return 0
        }
        emptyTicks = 0
        let n = min(count, frames)
        for i in 0..<n {
            dest[i] = storage[head]
            head = (head + 1) % capacity
        }
        count -= n
        if n > 0 {
            lastSample = dest[n - 1]
        }
        if n < frames {
            // Smooth 2ms fade-out (32 samples) to prevent step discontinuities.
            let fadeLen = min(32, frames - n)
            let startVal = Float(lastSample)
            for j in 0..<fadeLen {
                let gain = 1.0 - Float(j + 1) / Float(fadeLen)
                dest[n + j] = Int16(max(-32768.0, min(32767.0, startVal * gain)))
            }
            for j in (n + fadeLen)..<frames {
                dest[j] = 0
            }
            lastSample = 0
        }
        return n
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

    // Pre-allocated tick scratch buffers (40 ms @ 16 kHz = 640 frames).
    private let tickFrames = 640
    private var micScratch = [Int16](repeating: 0, count: 640)
    private var sysScratch = [Int16](repeating: 0, count: 640)
    private var monoOut = [Int16](repeating: 0, count: 640)
    private var stereoOut = [Int16](repeating: 0, count: 1280)

    func start() {
        let t = DispatchSource.makeTimerSource(
            queue: DispatchQueue(label: "sink.mixer", qos: .userInteractive))
        t.schedule(deadline: .now() + .milliseconds(40), repeating: .milliseconds(40), leeway: .milliseconds(2))
        t.setEventHandler { [weak self] in self?.tick() }
        t.resume()
        self.timer = t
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

        lock.lock()
        micCount = micRing.pop(into: &micScratch, frames: frames)
        sysCount = sysRing.pop(into: &sysScratch, frames: frames)
        micDepth = micRing.count
        sysDepth = sysRing.count

        let outBytes = (stereoOutput && micOnlySecs == nil) ? (frames * 4) : (frames * 2)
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

        if micCount > 0 {
            micHPF.processInPlace(&micScratch, count: frames)
        }

        if let maxSecs = micOnlySecs {
            // Mic-only enrollment mode: stream raw 16 kHz mono mic samples and stop on target duration.
            micScratch.withUnsafeBufferPointer { ptr in
                stdoutWriter.write(Data(buffer: ptr))
            }
            totalEmittedFrames += frames
            if Double(totalEmittedFrames) / outputSampleRate >= maxSecs {
                stdoutWriter.flush()
                logLine("mic-only capture finished (\(maxSecs)s)")
                exit(0)
            }
        } else if stereoOutput {
            // 2-channel interleaved: [mic_0, sys_0, mic_1, sys_1, ...]
            for i in 0..<frames {
                stereoOut[i * 2] = micScratch[i]
                stereoOut[i * 2 + 1] = sysScratch[i]
            }
            stereoOut.withUnsafeBufferPointer { ptr in
                stdoutWriter.write(Data(buffer: ptr))
            }
        } else {
            // Legacy mono mix (for Deepgram compatibility).
            for i in 0..<frames {
                let s = Int32(micScratch[i]) + Int32(sysScratch[i])
                monoOut[i] = Int16(clamping: s)
            }
            monoOut.withUnsafeBufferPointer { ptr in
                stdoutWriter.write(Data(buffer: ptr))
            }
        }

        // Smooth VU meter at ~8.3 Hz (every 3 x 40ms = 120ms).
        let rawMic = rms(micScratch, count: micCount)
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

// ---------- reusable zero-allocation converter ----------
final class StreamConverter {
    private var converter: AVAudioConverter?
    private var outBuffer: AVAudioPCMBuffer?
    private var outCapacity: AVAudioFrameCount = 0
    private let isMic: Bool

    init(isMic: Bool) {
        self.isMic = isMic
    }

    func reset() {
        converter = nil
    }

    func convertAndEmit(_ input: AVAudioPCMBuffer) {
        guard input.frameLength > 0 else { return }

        // Rebuild converter whenever ANY format property changes (sampleRate, channelCount, commonFormat).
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
            if fed {
                statusPtr.pointee = .noDataNow
                return nil
            }
            fed = true
            statusPtr.pointee = .haveData
            return input
        }
        if status == .error {
            return
        }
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
    guard let avFormat = AVAudioFormat(streamDescription: &asbd) else {
        return body(nil)
    }

    var sizeNeeded = 0
    var status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
        sb,
        bufferListSizeNeededOut: &sizeNeeded,
        bufferListOut: nil,
        bufferListSize: 0,
        blockBufferAllocator: nil,
        blockBufferMemoryAllocator: nil,
        flags: 0,
        blockBufferOut: nil
    )
    guard status == noErr, sizeNeeded > 0 else {
        return body(nil)
    }

    let raw = UnsafeMutableRawPointer.allocate(byteCount: sizeNeeded, alignment: 16)
    defer { raw.deallocate() }
    let ablPtr = raw.bindMemory(to: AudioBufferList.self, capacity: 1)

    var blockBuffer: CMBlockBuffer?
    status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
        sb,
        bufferListSizeNeededOut: nil,
        bufferListOut: ablPtr,
        bufferListSize: sizeNeeded,
        blockBufferAllocator: nil,
        blockBufferMemoryAllocator: nil,
        flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
        blockBufferOut: &blockBuffer
    )
    guard status == noErr, blockBuffer != nil else {
        return body(nil)
    }

    let pcm = AVAudioPCMBuffer(pcmFormat: avFormat, bufferListNoCopy: ablPtr, deallocator: nil)
    let result = body(pcm)
    _ = blockBuffer
    return result
}

// ---------- system audio (ScreenCaptureKit with automatic error recovery) ----------
final class SystemAudioCapture: NSObject, SCStreamDelegate, SCStreamOutput {
    private var stream: SCStream?
    private let converter = StreamConverter(isMic: false)
    private let noopVideo = NoopVideoSink()
    private let q = DispatchQueue(label: "sc.audio", qos: .userInteractive)
    private let videoQ = DispatchQueue(label: "sc.video.noop", qos: .background)
    private let controlQ = DispatchQueue(label: "sc.control")
    private var stopped = false
    private var restartTask: Task<Void, Never>?
    private var restartAttempts = 0

    func start() async throws {
        stopped = false
        restartAttempts = 0
        try await startStreamOnce()
    }

    private func startStreamOnce() async throws {
        let content = try await SCShareableContent.excludingDesktopWindows(
            false, onScreenWindowsOnly: false
        )
        guard let display = content.displays.first else {
            throw NSError(domain: "AudioCapture", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "no displays found"])
        }
        let filter = SCContentFilter(
            display: display,
            excludingApplications: [],
            exceptingWindows: []
        )
        let cfg = SCStreamConfiguration()
        cfg.capturesAudio = true
        cfg.excludesCurrentProcessAudio = true
        cfg.sampleRate = 48_000
        cfg.channelCount = 1
        // Minimal 2x2 @ 0.1 FPS dummy video sink satisfies SCStream requirements with near-zero GPU cost.
        cfg.width = 2
        cfg.height = 2
        cfg.minimumFrameInterval = CMTime(value: 10, timescale: 1)
        cfg.queueDepth = 3
        cfg.showsCursor = false

        let s = SCStream(filter: filter, configuration: cfg, delegate: self)
        try s.addStreamOutput(self, type: .audio, sampleHandlerQueue: q)
        try s.addStreamOutput(noopVideo, type: .screen, sampleHandlerQueue: videoQ)
        try await s.startCapture()
        self.stream = s
        logLine("system-audio: capture started (48kHz -> 16kHz)")
    }

    func stop() async {
        stopped = true
        restartTask?.cancel()
        restartTask = nil
        if let s = stream {
            stream = nil
            try? await s.stopCapture()
        }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sb: CMSampleBuffer,
                of type: SCStreamOutputType) {
        guard type == .audio, sb.isValid else { return }
        withPCMBuffer(of: sb) { pcm in
            guard let pcm = pcm else { return }
            converter.convertAndEmit(pcm)
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        errLine("system-audio stopped: \(error)")
        controlQ.async { [weak self] in
            guard let self = self, !self.stopped else { return }
            self.restartTask?.cancel()
            self.restartTask = Task { [weak self] in
                await self?.recoverLoop()
            }
        }
    }

    private func recoverLoop() async {
        let delays: [UInt64] = [500, 1_000, 2_000, 4_000, 8_000, 12_000]
        for (idx, delayMs) in delays.enumerated() {
            if stopped || Task.isCancelled { return }
            logLine("system-audio: attempting recovery #\(idx + 1) in \(delayMs)ms")
            try? await Task.sleep(nanoseconds: delayMs * 1_000_000)
            if stopped || Task.isCancelled { return }
            if let old = stream {
                stream = nil
                try? await old.stopCapture()
            }
            converter.reset()
            do {
                try await startStreamOnce()
                restartAttempts = 0
                logLine("system-audio: recovered cleanly after interruption")
                return
            } catch {
                restartAttempts = idx + 1
                errLine("system-audio recovery #\(idx + 1) failed: \(error)")
            }
        }
        errLine("system-audio: recovery exhausted after \(delays.count) attempts")
    }
}

final class NoopVideoSink: NSObject, SCStreamOutput {
    func stream(_ stream: SCStream, didOutputSampleBuffer sb: CMSampleBuffer,
                of type: SCStreamOutputType) {}
}

// ---------- microphone (AVAudioEngine with debounced route-change recovery) ----------
final class MicCapture {
    private var engine = AVAudioEngine()
    private let converter = StreamConverter(isMic: true)
    private var configObserver: NSObjectProtocol?
    private let restartQueue = DispatchQueue(label: "mic.restart")
    private var pendingRestart: DispatchWorkItem?
    private var stopped = false

    func start() throws {
        stopped = false
        try installAndStart()
        configObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.handleRouteChange()
        }
    }

    private func installAndStart() throws {
        let input = engine.inputNode
        let inFormat = input.outputFormat(forBus: 0)
        guard inFormat.sampleRate > 0, inFormat.channelCount > 0 else {
            throw NSError(domain: "Mic", code: 2,
                userInfo: [NSLocalizedDescriptionKey: "no input device"])
        }
        converter.reset()
        logLine("mic: installing tap sr=\(inFormat.sampleRate) ch=\(inFormat.channelCount)")
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: inFormat) { [weak self] buffer, _ in
            guard let self = self else { return }
            self.converter.convertAndEmit(buffer)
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
                do {
                    try self.installAndStart()
                    logLine("mic: recovered after audio route change")
                } catch {
                    errLine("mic: route recovery failed: \(error)")
                }
            }
            self.pendingRestart = item
            self.restartQueue.asyncAfter(deadline: .now() + 0.35, execute: item)
        }
    }

    func stop() {
        stopped = true
        restartQueue.sync {
            pendingRestart?.cancel()
            pendingRestart = nil
        }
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
    let sys = SystemAudioCapture()
    let mic = MicCapture()
    var micEnabled: Bool

    init(micEnabled: Bool) { self.micEnabled = micEnabled }

    func run() async {
        if micOnlySecs != nil {
            do {
                try mic.start()
            } catch {
                errLine("mic-only start failed: \(error)")
                exit(11)
            }
            await waitForExit()
            return
        }

        do {
            try await sys.start()
        } catch {
            errLine("system-audio start failed: \(error)")
            exit(10)
        }
        if micEnabled {
            do { try mic.start() }
            catch { errLine("mic start failed (continuing without mic): \(error)") }
        }
        await waitForExit()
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
        src.setEventHandler {
            var buf = [UInt8](repeating: 0, count: 256)
            let n = read(stdinFd, &buf, buf.count)
            if n <= 0 {
                Task { await Supervisor.shared?.shutdown(); exit(0) }
            }
        }
        src.resume()

        try? await Task.sleep(nanoseconds: UInt64.max)
    }

    func shutdown() async {
        if micEnabled || micOnlySecs != nil { mic.stop() }
        if micOnlySecs == nil { await sys.stop() }
        stdoutWriter.flush()
    }

    static var shared: Supervisor?
}

Sink.shared.start()

let sup = Supervisor(micEnabled: captureMic)
Supervisor.shared = sup

Task.detached {
    await sup.run()
}
dispatchMain()
