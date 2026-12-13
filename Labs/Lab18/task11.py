import numpy as np

from shared.frequency import apply_filter, gaussian, squared_distance
from shared.io import figure, parser_for, run, show_histogram, show_image
from shared.transforms import brightness, equalize


def sharpen(values, cutoff, gain):
    low_pass = gaussian(squared_distance(values.shape), cutoff)
    high_boost = 1 + gain * (1 - low_pass)
    return apply_filter(np.fft.fft2(values), high_boost)


def task(args, source):
    cutoff = 0.1
    gain = 1
    original = brightness(source)
    sharpened = sharpen(original, cutoff, gain)
    equalized = equalize(original)
    results = (
        ("Original", original),
        ("Sharpened", sharpened),
        ("Equalized", equalized),
        ("Sharpened → Equalized", equalize(sharpened)),
        ("Equalized → Sharpened", sharpen(equalized, cutoff, gain)),
    )
    axes = figure(2, len(results), "Task 11. Sharpening and histogram equalization", (16, 7))
    for column, (title, values) in enumerate(results):
        show_image(axes[0, column], values, title)
        lower, upper = np.percentile(values, [5, 95])
        endpoints = 100 * np.mean((values == 0) | (values == 255))
        show_histogram(axes[1, column], values,
                       f"P95 − P5 = {upper - lower:.1f}\nPixels at 0 or 255: {endpoints:.1f}%")


if __name__ == "__main__":
    run(parser_for("Compare the order of sharpening and histogram equalization"), task)
