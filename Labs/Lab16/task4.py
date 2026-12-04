from shared.io import figure, parser_for, run, show_histogram, show_image
from shared.transforms import brightness, equalize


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
