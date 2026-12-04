import math

from scipy import stats

from shared.io import figure, finite_number, parser_for, positive_number, run, show_histogram, show_image
from shared.transforms import brightness, match_distribution


def task(args, source):
    original = brightness(source)
    distributions = (
        ("Normal", stats.norm(loc=args.mean, scale=math.sqrt(args.variance))),
        ("Exponential", stats.expon(scale=args.exp_scale)),
        ("Cauchy", stats.cauchy(loc=args.cauchy_location, scale=args.cauchy_scale)),
    )
    results = [(title, *match_distribution(original, distribution)) for title, distribution in distributions]
    axes = figure(2, 4, "Task 5. Histogram matching", (15, 8))
    show_image(axes[0, 0], original, "Original brightness")
    show_histogram(axes[1, 0], original, "Original histogram")
    for column, (title, result, target) in enumerate(results, start=1):
        show_image(axes[0, column], result, title)
        show_histogram(axes[1, column], result, title, target)


if __name__ == "__main__":
    parser = parser_for("Match the brightness histogram to target distributions")
    parser.add_argument("--mean", type=finite_number, default=128, help="Normal distribution mean (128)")
    parser.add_argument("--variance", type=positive_number, default=900, help="Normal distribution variance (900)")
    parser.add_argument("--exp-scale", type=positive_number, default=50, help="Exponential distribution scale (50)")
    parser.add_argument("--cauchy-location", type=finite_number, default=128, help="Cauchy distribution location (128)")
    parser.add_argument("--cauchy-scale", type=positive_number, default=25, help="Cauchy distribution scale (25)")
    run(parser, task)
