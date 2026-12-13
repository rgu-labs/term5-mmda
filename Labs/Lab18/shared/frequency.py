import numpy as np


def squared_distance(shape):
    height, width = shape
    x = np.fft.fftfreq(width)
    y = np.fft.fftfreq(height)[:, None]
    return x**2 + y**2


def ideal(distance, cutoff):
    return distance <= cutoff**2


def butterworth(distance, cutoff, order):
    return 1 / (1 + (distance / cutoff**2)**order)


def gaussian(distance, cutoff):
    return np.exp(-distance / (2 * cutoff**2))


def apply_filter(spectrum, response):
    filtered = np.fft.ifft2(spectrum * response).real
    return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)
