"""Cross-channel acoustic echo-bleed suppressor for dual-channel (mic + system) capture.

On macOS laptops using built-in speakers (no headphones), ScreenCaptureKit (`sys`)
and AVAudioEngine (`mic`) can have a relative timing offset anywhere from -150 ms
to +350 ms depending on audio buffering and acoustic delay, and laptop speakers
heavily EQ/phase-shift the audio so raw waveform correlation often fails.

This suppressor works on 10 ms RMS loudness envelopes across a wide lag window
(-160 ms to +400 ms): loudness envelopes are completely invariant to speaker EQ,
phase shift, and room coloration, so speaker bleed correlates strongly with `sys`
while genuine near-field speech from the user breaks correlation immediately.
"""

from __future__ import annotations

import numpy as np


class EchoBleedSuppressor:
    def __init__(self, sample_rate: int = 16000):
        self.sr = sample_rate
        self.hop = 160  # 10 ms per envelope frame
        # Keep 1.2 seconds (120 envelope frames) of history for both channels.
        self.hist_len = 120
        self._sys_env_hist = np.zeros(self.hist_len, dtype=np.float32)
        self._mic_env_hist = np.zeros(self.hist_len, dtype=np.float32)
        self._sys_smooth = 0.0
        self._sys_recent_active_ms = 0.0
        self._hangover_ms = 0.0

    def process(self, mic: np.ndarray, sys_audio: np.ndarray) -> np.ndarray:
        """Return echo-suppressed mic samples (same length as `mic`)."""
        n = mic.size
        if n == 0 or sys_audio.size != n:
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

        # Track whether system audio has been active recently (covers up to 450 ms acoustic/buffer tail).
        alpha = 0.45 if sys_rms > self._sys_smooth else 0.06
        self._sys_smooth = alpha * sys_rms + (1.0 - alpha) * self._sys_smooth
        if sys_rms > 0.008:
            self._sys_recent_active_ms = 500.0
        else:
            self._sys_recent_active_ms = max(0.0, self._sys_recent_active_ms - chunk_ms)

        # No system audio recently -> pass mic completely untouched.
        if self._sys_recent_active_ms <= 0.0 and self._sys_smooth < 0.006:
            self._hangover_ms = 0.0
            return mic

        # Compare recent 600ms (60 frames) mic envelope against shifted sys envelope
        # across lags -160ms..+400ms (lags in 10ms steps: -16..+40).
        win = 50  # 500 ms window
        m_seg = self._mic_env_hist[-win:]
        m_centered = m_seg - m_seg.mean()
        m_norm = float(np.linalg.norm(m_centered))

        max_corr = 0.0
        if m_norm > 1e-4:
            # Positive lag = mic arrived AFTER sys (speaker -> room -> mic).
            # Negative lag = mic arrived slightly BEFORE sys (SCK buffer latency).
            for lag in range(-12, 42, 2):
                end_idx = self.hist_len - lag
                start_idx = end_idx - win
                if start_idx < 0 or end_idx > self.hist_len:
                    continue
                s_seg = self._sys_env_hist[start_idx:end_idx]
                s_centered = s_seg - s_seg.mean()
                s_norm = float(np.linalg.norm(s_centered))
                if s_norm > 1e-4:
                    c = float(np.dot(m_centered, s_centered)) / (m_norm * s_norm)
                    if c > max_corr:
                        max_corr = c

        # Recent peak ratio over last 500 ms (handles offset between sys and mic).
        sys_peak = float(np.max(self._sys_env_hist[-60:]) + 1e-9)
        ratio = mic_rms / sys_peak

        # Suppress when:
        # 1. Envelope correlates with system audio (corr >= 0.30) and mic isn't overwhelmingly louder
        #    than speaker playback (true near-field barge-in usually breaks envelope correlation).
        # 2. Or mic level is modest (< 0.85x sys peak) while system audio is actively playing
        #    and correlation is positive (>= 0.18).
        # 3. Or weak background bleed (< 0.30x sys peak).
        is_bleed = (
            (max_corr >= 0.30 and ratio < 2.2)
            or (max_corr >= 0.18 and ratio < 0.90)
            or (ratio < 0.30 and sys_peak > 0.015)
        )

        if is_bleed:
            self._hangover_ms = 220.0
            return mic * 0.02
        if self._hangover_ms > 0.0 and ratio < 1.1:
            self._hangover_ms = max(0.0, self._hangover_ms - chunk_ms)
            return mic * 0.05
        self._hangover_ms = 0.0
        return mic
