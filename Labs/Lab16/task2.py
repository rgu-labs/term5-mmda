import numpy as np
from PIL import Image

from common import display_image, figure, parser_for, run, show_image, threshold_value


def crop_box(width, height, requested):
    if requested is None:
        crop_width, crop_height = max(1, width // 2), max(1, height // 2)
        left, top = (width - crop_width) // 2, (height - crop_height) // 2
        return left, top, left + crop_width, top + crop_height

    left, top, right, bottom = requested
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"Crop must be nonempty and fit within the {width} × {height} image.")
    return left, top, right, bottom


def transformations(source, threshold, crop):
    original = display_image(source)
    box = crop_box(original.width, original.height, crop)
    gray = source.convert("L")
    inverted = np.array(original)
    inverted[..., :3] = 255 - inverted[..., :3]
    thresholded = np.array(original)
    thresholded[np.asarray(gray) < threshold, :3] = 0
    return original, (
        ("inverted", "Color inversion", Image.fromarray(inverted)),
        ("grayscale", "Grayscale", gray),
        ("rotated_ccw", "Rotate 90° counterclockwise", original.transpose(Image.Transpose.ROTATE_90)),
        ("cropped", "Crop", original.crop(box)),
        ("thresholded", f"Black out pixels with I < {threshold}", Image.fromarray(thresholded)),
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
