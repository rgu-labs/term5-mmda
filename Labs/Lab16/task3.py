from shared.io import figure, parser_for, positive_number, run, show_image, threshold_value
from shared.transforms import (
    binary_threshold, brightness, gamma_correction, highlight_range_on_dark,
    highlight_range_preserving_brightness, logarithmic, negative, stretch_and_saturate,
)


def brightness_transforms(values, threshold, gamma, a=64, b=192):
    return (
        ("Original brightness", values),
        ("Negative", negative(values)),
        (f"Binary threshold I ≥ {threshold}", binary_threshold(values, threshold)),
        ("Logarithmic", logarithmic(values)),
        (f"Gamma correction, γ = {gamma:g}", gamma_correction(values, gamma)),
        (f"4. Stretch and saturate [{a}, {b}]", stretch_and_saturate(values, a, b)),
        (f"5. Highlight [{a}, {b}] on dark", highlight_range_on_dark(values, a, b)),
        (f"6. Highlight [{a}, {b}] on original", highlight_range_preserving_brightness(values, a, b)),
    )


def task(args, source):
    if args.a >= args.b:
        raise ValueError("Brightness boundaries must satisfy A < B.")
    results = brightness_transforms(brightness(source), args.threshold, args.gamma, args.a, args.b)
    axes = figure(2, 4, "Task 3. Brightness transformations", (15, 8))
    for axis, (title, array) in zip(axes.flat, results, strict=True):
        show_image(axis, array, title)


if __name__ == "__main__":
    parser = parser_for("Apply brightness transformations")
    parser.add_argument("--threshold", type=threshold_value, default=128, help="Binary threshold (128)")
    parser.add_argument("--gamma", type=positive_number, default=0.5, help="Gamma exponent (0.5)")
    parser.add_argument("--a", type=threshold_value, default=64, help="Lower range boundary A (64)")
    parser.add_argument("--b", type=threshold_value, default=192, help="Upper range boundary B (192)")
    run(parser, task)
