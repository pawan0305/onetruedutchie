"""Cross-channel acoustic echo-bleed suppressor for dual-channel (mic + system) capture.

When a user is on a Teams/Zoom call using MacBook speakers (no headphones),
remote audio from Channel 1 (sys) leaks acoustically into Channel 0 (mic) with
a small delay (5–75 ms). Without suppression, Whisper transcribes the remote
speaker TWICE — once on `sys` and once (noisier, misattributed to "You") on `mic`.

This lightweight filter keeps a short rolling reference buffer of `sys`, checks
normalized cross-correlation & energy ratio on each 32ms frame, and suppresses
mic frames that are purely speaker bleed while letting genuine near-field
barge-in speech pass through cleanly.
"""

from __future__ import annotations

import numpy as np


class EchoBleedSuppressor:
    def __init__(self, sample_rate: int = 16000, max_delay_ms: int = 90):
        self.sr = sample_rate
        self.ref_len = int(sample_rate * (max_delay_ms + 80) / 1000)
        self._sys_ring = np.zeros(self.ref_len, dtype=np.float32)
        self._sys_env = 0.0
        self._hangover_frames = 0

    def process(self, mic: np.ndarray, sys_audio: np.ndarray) -> np.ndarray:
        """Return cleaned mic frame (same shape as `mic`)."""
        n = mic.size
        if n == 0 or sys_audio.size != n:
            return mic

        # Update rolling sys reference buffer.
        if n >= self.ref_len:
            self._sys_ring[:] = sys_audio[-self.ref_len :]
        else:
            self._sys_ring = np.roll(self._sys_ring, -n)
            self._sys_ring[-n:] = sys_audio

        sys_rms = float(np.sqrt(np.mean(sys_audio * sys_audio)) + 1e-9)
        mic_rms = float(np.sqrt(np.mean(mic * mic)) + 1e-9)

        # Smooth system envelope (handles ~100ms room reverberation tail).
        alpha = 0.35 if sys_rms > self._sys_env else 0.08
        self._sys_env = alpha * sys_rms + (1.0 - alpha) * self._sys_env

        # If system audio is quiet, pass mic through completely untouched.
        if self._sys_env < 0.012:
            self._hangover_frames = 0
            return mic

        # Fast energy ratio check: genuine near-field speech is typically loud
        # relative to bleed, whereas laptop speaker bleed is usually weaker than
        # or comparable to the digital loopback level.
        ratio = mic_rms / (self._sys_env + 1e-9)

        # Compute peak normalized cross-correlation against delayed sys (0..80ms)
        # using 4x decimated signals for sub-millisecond speed (~0.08ms/frame).
        mic_d = mic[::4]
        ref_d = self._sys_ring[::4]
        m_norm = float(np.linalg.norm(mic_d))
        max_corr = 0.0
        if m_norm > 1e-5 and ref_d.size > mic_d.size:
            # Slide across recent lags (0..80ms => ~0..320 decimated samples).
            w = mic_d.size
            max_lags = min(ref_d.size - w, 85)
            # Check envelope correlation too (robust to speaker non-linearities/phase).
            mic_env = np.abs(mic_d)
            mic_env = mic_env - mic_env.mean()
            me_norm = float(np.linalg.norm(mic_env))
            start_idx = ref_d.size - w
            for lag in range(0, max_lags, 2):
                seg = ref_d[start_idx - lag : start_idx - lag + w]
                s_norm = float(np.linalg.norm(seg))
                if s_norm > 1e-5:
                    c = abs(float(np.dot(mic_d, seg)) / (m_norm * s_norm))
                    if c > max_corr:
                        max_corr = c
                if me_norm > 1e-5:
                    se = np.abs(seg)
                    se = se - se.mean()
                    se_norm = float(np.linalg.norm(se))
                    if se_norm > 1e-5:
                        ce = float(np.dot(mic_env, se)) / (me_norm * se_norm)
                        if ce > max_corr:
                            max_corr = ce

        # Decision:
        # 1. High correlation (>= 0.34) and mic isn't overwhelmingly louder than sys => echo bleed.
        # 2. Or very weak mic (< 0.22 * sys_env) while sys is actively speaking => background bleed.
        is_bleed = (max_corr >= 0.34 and ratio < 1.35) or (
            ratio < 0.22 and self._sys_env > 0.025
        )
        if is_bleed:
            self._hangover_frames = 3  # ~96ms reverb tail
            return mic * 0.04
        if self._hangover_frames > 0 and ratio < 0.55:
            self._hangover_frames -= 1
            return mic * 0.12
        self._hangover_frames = 0
        return mic
