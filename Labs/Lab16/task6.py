from common import brightness, figure, parser_for, run, show_histogram, show_image


def task(args, source):
    original = brightness(source)
    images = (original, original & 0xFE, original & 0x7F)
    titles = ("Original brightness", "Least significant bit cleared", "Most significant bit cleared")
    histogram_titles = ("Original histogram", "Even levels only", "Levels i and i + 128 combined")
    axes = figure(2, 3, "Task 6. Bit planes", (12, 8))
    for column, (array, title, histogram_title) in enumerate(zip(images, titles, histogram_titles, strict=True)):
        show_image(axes[0, column], array, title)
        show_histogram(axes[1, column], array, histogram_title)


if __name__ == "__main__":
    run(parser_for("Show how clearing the least and most significant bits affects the histogram"), task)
