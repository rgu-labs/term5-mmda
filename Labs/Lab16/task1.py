from textwrap import fill
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import label

from common import brightness, display_image, figure, parser_for, run, show_image, threshold_value


def find_regions(values, threshold):
    matches = np.abs(values.astype(np.int16) - threshold) <= 2
    return cast(tuple[NDArray[np.signedinteger], int], label(matches))


def task(args, source):
    bands = source.getbands()
    filename = fill(f"File: {args.image.name}", width=80)
    metadata = (
        f"Format: {source.format}  |  Size: {source.width} × {source.height} pixels\n"
        f"Color mode: {source.mode}  |  Channels: {len(bands)} ({', '.join(bands)})"
    )

    regions, count = find_regions(brightness(source), args.threshold)
    sizes = np.bincount(regions.ravel(), minlength=count + 1)[1:]
    print(f"Regions found: {count}")
    # for number, size in enumerate(sizes, start=1):
    #     print(f"Region {number}: {size} pixels")

    original = display_image(source)
    highlighted = np.array(original.convert("RGBA"))
    highlighted[regions > 0] = (255, 72, 32, 255)
    left, right = figure(1, 2, "Task 1. Region detection", (10, 5))[0]
    left.figure.suptitle(f"{filename}\n{metadata}", fontsize=11)
    show_image(left, original, "Original image")
    show_image(right, highlighted, f"|I − {args.threshold}| ≤ 2. Regions: {count}")


if __name__ == "__main__":
    parser = parser_for("Find regions with brightness within b ± 2")
    parser.add_argument("--threshold", type=threshold_value, default=128, help="Threshold b (128)")
    run(parser, task)
