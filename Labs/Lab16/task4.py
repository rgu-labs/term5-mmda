import numpy as np

from common import brightness, figure, histogram, levels, parser_for, run, show_histogram, show_image


def equalize(values):
    counts = histogram(values)
    cumulative = counts.cumsum()
    first = cumulative[np.flatnonzero(counts)[0]]
    if first == values.size:
        return values.copy()
    mapping = levels((cumulative - first) * (255 / (values.size - first)))
    return mapping[values]


def task(args, source):
    original = brightness(source)
    result = equalize(original)
    axes = figure(2, 2, "Task 4. Histogram equalization", (10, 8))
    show_image(axes[0, 0], original, "Before equalization")
    show_image(axes[0, 1], result, "After equalization")
    show_histogram(axes[1, 0], original, "Original histogram")
    show_histogram(axes[1, 1], result, "Equalized histogram")


if __name__ == "__main__":
    run(parser_for("Equalize the brightness histogram"), task)
