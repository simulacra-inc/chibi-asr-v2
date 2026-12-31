"""The log-mel front end, the same computation as simulacra-inc/chibi-asr's."""
import numpy as np
import torch
from torch import nn


def mel_filters(audio):
    """HTK mel scale from f_min to f_max in n_mels unnormalised triangles -> (n_fft // 2 + 1, n_mels)."""
    hz_to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel_to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    freqs = np.linspace(0, audio.sample_rate / 2, audio.n_fft // 2 + 1)
    points = mel_to_hz(np.linspace(hz_to_mel(audio.f_min), hz_to_mel(audio.f_max), audio.n_mels + 2))
    fb = np.zeros((audio.n_fft // 2 + 1, audio.n_mels), np.float32)
    for m in range(audio.n_mels):
        lo, mid, hi = points[m:m + 3]
        fb[:, m] = np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return torch.from_numpy(fb)


class Frontend(nn.Module):
    """Samples in -1..1 -> log-mel, normalised with the training data's mean and deviation of each band."""

    def __init__(self, audio):
        super().__init__()
        self.audio = audio
        self.register_buffer("window", torch.hann_window(audio.window), persistent=False)
        self.register_buffer("filters", mel_filters(audio), persistent=False)
        self.register_buffer("mean", torch.zeros(audio.n_mels))
        self.register_buffer("std", torch.ones(audio.n_mels))

    def frames_of(self, samples):
        """Samples -> log-mel frames; windows never reach past the end."""
        return max(0, (samples - self.audio.window) // self.audio.hop + 1)

    def forward(self, wav):
        """(N,) with N at least one window -> (T, n_mels)"""
        a = self.audio
        spec = torch.fft.rfft(wav.unfold(0, a.window, a.hop) * self.window, n=a.n_fft)
        logmel = torch.log((spec.real ** 2 + spec.imag ** 2) @ self.filters + a.log_floor)
        return (logmel - self.mean) / self.std
