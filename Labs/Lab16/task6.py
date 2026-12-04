from shared.io import figure, parser_for, run, show_histogram, show_image
from shared.transforms import brightness, clear_highest_bit, clear_lowest_bit


def task(args, source):
    original = brightness(source)
    images = (original, clear_lowest_bit(original), clear_highest_bit(original))
    titles = ("Original brightness", "LSB cleared", "MSB cleared")
    histogram_titles = ("Original histogram", "LSB cleared", "MSB cleared")
    axes = figure(2, 3, "Task 6. Bit planes", (12, 8))
    for column, (array, title, histogram_title) in enumerate(zip(images, titles, histogram_titles, strict=True)):
        show_image(axes[0, column], array, title)
        show_histogram(axes[1, column], array, histogram_title)


if __name__ == "__main__":
    run(parser_for("Show how clearing the least and most significant bits affects the histogram"), task)
