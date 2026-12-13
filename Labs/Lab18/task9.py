import numpy as np

from shared.frequency import apply_filter, butterworth, gaussian, ideal, squared_distance
from shared.io import figure, parser_for, run, show_image
from shared.transforms import brightness


def task(args, source):
    original = brightness(source)
    spectrum = np.fft.fft2(original)
    distance = squared_distance(original.shape)
    order = 2
    axes = figure(2, 4, "Task 9. Low-pass filtering", (14, 8))
    show_image(axes[0, 0], original, "Original")
    axes[1, 0].set_axis_off()

    for row, cutoff in enumerate((0.03, 0.1)):
        filters = (
            ("Ideal", ideal(distance, cutoff)),
            (f"Butterworth (n = {order})", butterworth(distance, cutoff, order)),
            ("Gaussian", gaussian(distance, cutoff)),
        )
        for column, (name, response) in enumerate(filters, start=1):
            show_image(axes[row, column], apply_filter(spectrum, response),
                       f"{name}, cutoff = {cutoff}")


if __name__ == "__main__":
    run(parser_for("Compare ideal, Butterworth and Gaussian smoothing"), task)
