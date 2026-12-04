from shared.io import figure, parser_for, run, show_image, threshold_value
from shared.transforms import (
    black_out_below, brightness, crop_box, crop_image, display_image, grayscale_image,
    invert_colors, rotate_counterclockwise,
)


def transformations(source, threshold, crop):
    original = display_image(source)
    box = crop_box(original.width, original.height, crop)
    gray = brightness(source)
    return original, (
        ("inverted", "Color inversion", invert_colors(original)),
        ("grayscale", "Grayscale", grayscale_image(gray)),
        ("rotated_ccw", "Rotate 90° counterclockwise", rotate_counterclockwise(original)),
        ("cropped", "Crop", crop_image(original, box)),
        ("thresholded", f"Black out pixels with I < {threshold}", black_out_below(original, gray, threshold)),
    )


def task(args, source):
    original, results = transformations(source, args.threshold, args.crop)
    axes = figure(2, 3, "Task 2. Image processing", (12, 8)).flat
    show_image(next(axes), original, "Original image")
    for axis, (suffix, title, result) in zip(axes, results, strict=True):
        show_image(axis, result, title)
        path = args.image.with_name(f"{args.image.stem}_{suffix}.png")
        result.save(path)
        print(f"Saved: {path}")


if __name__ == "__main__":
    parser = parser_for("Show five image transformations in one window")
    parser.add_argument("--threshold", type=threshold_value, default=128, help="Brightness threshold (128)")
    parser.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="Crop coordinates with exclusive right and bottom edges")
    run(parser, task)
