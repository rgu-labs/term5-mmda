import math

import numpy as np
from scipy import stats

from common import brightness, figure, finite_number, histogram, levels, parser_for, positive_number, run, show_histogram, show_image


def match_distribution(values, distribution):
    edges = np.clip(np.arange(257) - 0.5, 0, 255)
    if distribution.cdf(0) > 0.5:
        edge_probabilities = distribution.sf(edges)
        low, high = edge_probabilities[-1], edge_probabilities[0]
        quantile = distribution.isf
        descending = True
    else:
        edge_probabilities = distribution.cdf(edges)
        low, high = edge_probabilities[0], edge_probabilities[-1]
        quantile = distribution.ppf
        descending = False
    mass = high - low
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Could not compute the probability between 0 and 255 for the given parameters.")

    counts = histogram(values)
    ranks = (counts.cumsum() - counts / 2) / values.size
    if descending:
        ranks = 1 - ranks
    present = counts > 0
    mapped = quantile(low + ranks[present] * mass)
    if not np.all(np.isfinite(mapped)):
        raise ValueError("Could not compute finite quantiles for the given parameters.")
    lookup = np.zeros(256, dtype=np.uint8)
    lookup[present] = levels(mapped)
    target = np.abs(np.diff(edge_probabilities)) / mass
    return lookup[values], target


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
