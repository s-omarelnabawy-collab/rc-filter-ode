"""Test signals and measurements used by the comparison."""
import numpy as np

SAMPLE_RATE = 8000


def make_voice(seconds=2.0, fs=SAMPLE_RATE):
    """Build a speech-like test signal: a gliding pitch, harmonics and syllable-like bursts."""
    t = np.arange(int(seconds * fs)) / fs
    pitch = 125 + 18 * np.sin(2 * np.pi * 0.8 * t)
    phase = 2 * np.pi * np.cumsum(pitch) / fs
    voice = np.zeros(len(t))
    for harmonic in range(1, 24):
        frequency = 125 * harmonic
        resonance = sum(np.exp(-(((frequency - centre) / width) ** 2))
                        for centre, width in ((500, 180), (1200, 260), (2500, 350)))
        voice += (resonance + 0.05) / harmonic**0.5 * np.sin(harmonic * phase)
    envelope = np.clip(np.sin(2 * np.pi * 1.6 * t), 0, None) ** 0.7
    voice *= envelope
    return 0.35 * voice / np.max(np.abs(voice)), fs


def moving_average(samples, length=4):
    """Average each sample with the ones before it, starting from rest."""
    return np.convolve(samples, np.ones(length) / length)[: len(samples)]


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def max_error(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        raise ValueError("Both signals must have the same length.")
    return float(np.abs(actual - expected).max())


def tone_amplitude(samples, fs, frequency, start, stop):
    """Least-squares amplitude of one frequency on samples[start:stop]."""
    angle = 2 * np.pi * frequency * np.arange(start, stop) / fs
    basis = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    return float(np.hypot(*np.linalg.lstsq(basis, samples[start:stop], rcond=None)[0]))
