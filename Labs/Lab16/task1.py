from textwrap import fill

from shared.io import figure, parser_for, run, show_image, threshold_value
from shared.transforms import brightness, display_image, find_regions, highlight_regions


def task(args, source):
    bands = source.getbands()
    filename = fill(f"File: {args.image.name}", width=80)
    metadata = (
        f"Format: {source.format}  |  Size: {source.width} × {source.height} pixels\n"
        f"Color mode: {source.mode}  |  Channels: {len(bands)} ({', '.join(bands)})"
    )

    regions, count = find_regions(brightness(source), args.threshold)
    print(f"Regions found: {count}")

    original = display_image(source)
    highlighted = highlight_regions(original, regions)
    left, right = figure(1, 2, "Task 1. Region detection", (10, 5))[0]
    left.figure.suptitle(f"{filename}\n{metadata}", fontsize=11)
    show_image(left, original, "Original image")
    show_image(right, highlighted, f"|I − {args.threshold}| ≤ 2. Regions: {count}")


if __name__ == "__main__":
    parser = parser_for("Find regions with brightness within b ± 2")
    parser.add_argument("--threshold", type=threshold_value, default=128, help="Threshold b (128)")
    run(parser, task)
