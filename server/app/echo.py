"""Cross-channel acoustic echo-bleed suppressor for dual-channel (mic + system) capture.

On macOS laptops using built-in speakers (no headphones), ScreenCaptureKit (`sys`)
and AVAudioEngine (`mic`) can have a relative timing offset anywhere from -160 ms
to +450 ms depending on audio buffering and acoustic delay, and laptop speakers
heavily EQ/phase-shift the audio so raw waveform correlation often fails.

This suppressor works on 10 ms RMS loudness envelopes across a wide lag window
(-160 ms to +450 ms): loudness envelopes are invariant to speaker EQ, phase shift,
and room coloration, so speaker bleed correlates strongly with `sys` while genuine
near-field speech from the user breaks correlation immediately.

Confirmed bleed is hard-gated to 0.0 (rather than attenuated to 0.02, which Silero
VAD v5 still detects as speech) so bleed never wakes mic VAD or wastes GPU STT passes.
"""

from __future__ import annotations

import numpy as np


class EchoBleedSuppressor:
    def __init__(self, sample_rate: int = 16000):
        self.sr = sample_rate
        self.hop = 160  # 10 ms per envelope frame
        # Keep 1.3 seconds (130 envelope frames) of history for both channels.
        self.hist_len = 130
        self._sys_env_hist = np.zeros(self.hist_len, dtype=np.float32)
        self._mic_env_hist = np.zeros(self.hist_len, dtype=np.float32)
        self._sys_smooth = 0.0
        self._sys_recent_active_ms = 0.0
        self._hangover_ms = 0.0
        self.bleed_active: bool = False

    def process(
        self,
        mic: np.ndarray,
        sys_audio: np.ndarray,
        sys_vad_active: bool = False,
    ) -> np.ndarray:
        """Return echo-suppressed mic samples (same length as `mic`)."""
        n = mic.size
        if n == 0 or sys_audio.size != n:
            self.bleed_active = False
            return mic

        # Update 10 ms RMS envelope rings.
        n_hops = n // self.hop
        if n_hops > 0:
            s_frames = sys_audio[: n_hops * self.hop].reshape(n_hops, self.hop)
            m_frames = mic[: n_hops * self.hop].reshape(n_hops, self.hop)
            s_env = np.sqrt(np.mean(s_frames * s_frames, axis=1) + 1e-10).astype(np.float32)
            m_env = np.sqrt(np.mean(m_frames * m_frames, axis=1) + 1e-10).astype(np.float32)

            if n_hops >= self.hist_len:
                self._sys_env_hist[:] = s_env[-self.hist_len :]
                self._mic_env_hist[:] = m_env[-self.hist_len :]
            else:
                self._sys_env_hist = np.roll(self._sys_env_hist, -n_hops)
                self._mic_env_hist = np.roll(self._mic_env_hist, -n_hops)
                self._sys_env_hist[-n_hops:] = s_env
                self._mic_env_hist[-n_hops:] = m_env

        chunk_ms = (n / self.sr) * 1000.0
        sys_rms = float(np.sqrt(np.mean(sys_audio * sys_audio)) + 1e-9)
        mic_rms = float(np.sqrt(np.mean(mic * mic)) + 1e-9)

        # Track whether system audio has been active recently (covers up to 550 ms acoustic/buffer tail).
        alpha = 0.45 if sys_rms > self._sys_smooth else 0.06
        self._sys_smooth = alpha * sys_rms + (1.0 - alpha) * self._sys_smooth
        if sys_rms > 0.006 or sys_vad_active:
            self._sys_recent_active_ms = 550.0
        else:
            self._sys_recent_active_ms = max(0.0, self._sys_recent_active_ms - chunk_ms)

        # No system audio recently -> pass mic completely untouched.
        if self._sys_recent_active_ms <= 0.0 and self._sys_smooth < 0.005:
            self._hangover_ms = 0.0
            self.bleed_active = False
            return mic

        # Compare recent 500 ms (50 frames) mic envelope against shifted sys envelope
        # across lags -160 ms..+450 ms (in 20 ms steps).
        # Positive lag = mic arrived AFTER sys (speaker -> room -> mic).
        # Negative lag = mic arrived slightly BEFORE sys (SCK buffer latency).
        win = 50
        max_corr = 0.0
        for lag in range(-16, 46, 2):
            m_end = self.hist_len + min(0, lag)
            m_start = m_end - win
            s_end = self.hist_len - max(0, lag)
            s_start = s_end - win
            if m_start < 0 or s_start < 0 or m_end > self.hist_len or s_end > self.hist_len:
                continue
            m_seg = self._mic_env_hist[m_start:m_end]
            m_centered = m_seg - m_seg.mean()
            m_norm = float(np.linalg.norm(m_centered))
            if m_norm <= 1e-4:
                continue
            s_seg = self._sys_env_hist[s_start:s_end]
            s_centered = s_seg - s_seg.mean()
            s_norm = float(np.linalg.norm(s_centered))
            if s_norm > 1e-4:
                c = float(np.dot(m_centered, s_centered)) / (m_norm * s_norm)
                if c > max_corr:
                    max_corr = c

        # Recent peak ratio over last 600 ms (handles offset between sys and mic).
        sys_peak = float(np.max(self._sys_env_hist[-60:]) + 1e-9)
        ratio = mic_rms / sys_peak

        # Suppress when:
        # 1. Strong envelope correlation with system audio (corr >= 0.40) and mic isn't much louder
        #    than speaker playback (true near-field barge-in breaks envelope correlation).
        # 2. Or clear correlation (corr >= 0.28) with softer mic (< 0.72x sys peak).
        # 3. Or sys VAD actively speaking with correlated quiet mic (corr >= 0.22 and ratio < 0.50).
        # 4. Or very weak background bleed (< 0.16x sys peak) while speakers are loud.
        # (Tightened against false-positive 31-lag noise so rapid barge-in on mic is never dropped;
        # Layer 2 semantic text dedup & Layer 3 voiceprint match catch any residual bleed.)
        is_bleed = (
            (max_corr >= 0.40 and ratio < 1.8)
            or (max_corr >= 0.28 and ratio < 0.72)
            or (sys_vad_active and max_corr >= 0.22 and ratio < 0.50)
            or (ratio < 0.16 and sys_peak > 0.025)
        )

        if is_bleed:
            self._hangover_ms = 180.0
            self.bleed_active = True
            return np.zeros_like(mic)
        if self._hangover_ms > 0.0 and ratio < 0.95:
            self._hangover_ms = max(0.0, self._hangover_ms - chunk_ms)
            self.bleed_active = True
            return np.zeros_like(mic)
        self._hangover_ms = 0.0
        self.bleed_active = False
        return mic
