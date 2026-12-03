import numpy as np

from common import brightness, figure, levels, parser_for, positive_number, run, show_image, threshold_value


def brightness_transforms(values, threshold, gamma):
    return (
        ("Original brightness", values),
        ("Negative", 255 - values),
        (f"Binary threshold I ≥ {threshold}", np.where(values >= threshold, 255, 0).astype(np.uint8)),
        ("Logarithmic", levels(255 * np.log1p(values.astype(float)) / np.log(256))),
        (f"Power law, γ = {gamma:g}", levels(255 * (values / 255) ** gamma)),
        ("Piecewise linear", levels(np.interp(values, [0, 64, 192, 255], [0, 0, 255, 255]))),
    )


def task(args, source):
    axes = figure(2, 3, "Task 3. Brightness transformations", (12, 8))
    for axis, (title, array) in zip(axes.flat, brightness_transforms(brightness(source), args.threshold, args.gamma), strict=True):
        show_image(axis, array, title)


if __name__ == "__main__":
    parser = parser_for("Apply brightness transformations")
    parser.add_argument("--threshold", type=threshold_value, default=128, help="Binary threshold (128)")
    parser.add_argument("--gamma", type=positive_number, default=0.5, help="Gamma exponent (0.5)")
    run(parser, task)
