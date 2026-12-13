import numpy as np

from shared.frequency import apply_filter, butterworth, gaussian, ideal, squared_distance
from shared.io import figure, parser_for, run, show_image
from shared.transforms import brightness


def task(args, source):
    original = brightness(source)
    spectrum = np.fft.fft2(original)
    distance = squared_distance(original.shape)
    cutoff = 0.1
    order = 2
    filters = (
        ("Ideal", ideal(distance, cutoff)),
        (f"Butterworth (n = {order})", butterworth(distance, cutoff, order)),
        ("Gaussian", gaussian(distance, cutoff)),
    )
    axes = figure(1, 4, "Task 10. High-pass sharpening", (14, 5))
    show_image(axes[0, 0], original, "Original")
    for column, (name, low_pass) in enumerate(filters, start=1):
        high_pass = 1 - low_pass
        show_image(axes[0, column], apply_filter(spectrum, 1 + high_pass),
                   f"{name}, cutoff = {cutoff}")


if __name__ == "__main__":
    run(parser_for("Compare ideal, Butterworth and Gaussian sharpening"), task)
