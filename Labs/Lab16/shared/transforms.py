import math
from itertools import accumulate

import numpy as np
from PIL import Image


def brightness(source):
    rgb = source.convert("RGB")
    gray = bytearray(source.width * source.height)
    for index, (red, green, blue) in enumerate(rgb.getdata()):
        gray[index] = (19595 * red + 38470 * green + 7471 * blue + 32768) >> 16
    return np.frombuffer(gray, dtype=np.uint8).reshape(source.height, source.width)


def display_image(source):
    has_alpha = any(band.upper() == "A" for band in source.getbands())
    return source.convert("RGBA" if has_alpha or "transparency" in source.info else "RGB")


def level(value):
    return min(255, max(0, round(value)))


def map_pixels(values, transform):
    result = np.empty_like(values)
    for index, value in enumerate(values.flat):
        result.flat[index] = transform(int(value))
    return result


def histogram(values):
    counts = [0] * 256
    for value in values.flat:
        counts[value] += 1
    return np.array(counts)


def find_regions(values, threshold):
    height, width = values.shape
    regions = np.zeros(values.shape, dtype=np.intp)
    count = 0
    for y in range(height):
        for x in range(width):
            if regions[y, x] or abs(int(values[y, x]) - threshold) > 2:
                continue
            count += 1
            regions[y, x] = count
            pending = [(y, x)]
            while pending:
                row, column = pending.pop()
                for ny, nx in ((row - 1, column), (row + 1, column),
                               (row, column - 1), (row, column + 1)):
                    if (0 <= ny < height and 0 <= nx < width
                            and not regions[ny, nx]
                            and abs(int(values[ny, nx]) - threshold) <= 2):
                        regions[ny, nx] = count
                        pending.append((ny, nx))
    return regions, count


def highlight_regions(source, regions):
    highlighted = np.array(source.convert("RGBA"))
    for y, row in enumerate(regions):
        for x, region in enumerate(row):
            if region:
                highlighted[y, x] = (255, 72, 32, 255)
    return highlighted


def crop_box(width, height, requested):
    if requested is None:
        crop_width, crop_height = max(1, width // 2), max(1, height // 2)
        left, top = (width - crop_width) // 2, (height - crop_height) // 2
        return left, top, left + crop_width, top + crop_height

    left, top, right, bottom = requested
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"Crop must be nonempty and fit within the {width} × {height} image.")
    return left, top, right, bottom


def invert_colors(image):
    result = Image.new(image.mode, image.size)
    source = image.load()
    output = result.load()
    for y in range(image.height):
        for x in range(image.width):
            red, green, blue, *alpha = source[x, y]
            output[x, y] = (255 - red, 255 - green, 255 - blue, *alpha)
    return result


def rotate_counterclockwise(image):
    result = Image.new(image.mode, (image.height, image.width))
    source = image.load()
    output = result.load()
    for y in range(image.height):
        for x in range(image.width):
            output[y, image.width - 1 - x] = source[x, y]
    return result


def crop_image(image, box):
    left, top, right, bottom = box
    result = Image.new(image.mode, (right - left, bottom - top))
    source = image.load()
    output = result.load()
    for y in range(top, bottom):
        for x in range(left, right):
            output[x - left, y - top] = source[x, y]
    return result


def black_out_below(image, gray, threshold):
    result = Image.new(image.mode, image.size)
    source = image.load()
    output = result.load()
    for y in range(image.height):
        for x in range(image.width):
            pixel = source[x, y]
            output[x, y] = (0, 0, 0, *pixel[3:]) if gray[y, x] < threshold else pixel
    return result


def grayscale_image(values):
    return Image.fromarray(values)


def negative(values):
    return map_pixels(values, lambda value: 255 - value)


def binary_threshold(values, threshold):
    return map_pixels(values, lambda value: 255 if value >= threshold else 0)


def logarithmic(values):
    scale = 255 / math.log(256)
    return map_pixels(values, lambda value: level(scale * math.log1p(value)))


def gamma_correction(values, gamma):
    return map_pixels(values, lambda value: level(255 * (value / 255) ** gamma))


def stretch_and_saturate(values, a, b):
    brightness_at_a = a / 2
    slope = (255 - brightness_at_a) / (b - a)

    def transform(value):
        if value < a:
            return level(value / 2)
        if value <= b:
            return level(brightness_at_a + slope * (value - a))
        return 255

    return map_pixels(values, transform)


def highlight_range_on_dark(values, a, b):
    return map_pixels(values, lambda value: 255 if a <= value <= b else 32)


def highlight_range_preserving_brightness(values, a, b):
    return map_pixels(values, lambda value: 255 if a <= value <= b else value)


def clear_lowest_bit(values):
    return map_pixels(values, lambda value: value & 0xFE)


def clear_highest_bit(values):
    return map_pixels(values, lambda value: value & 0x7F)


def equalize(values):
    counts = histogram(values)
    cumulative = list(accumulate(int(count) for count in counts))
    first = next(total for total in cumulative if total)
    if first == values.size:
        return values.copy()
    scale = 255 / (values.size - first)
    mapping = [level((total - first) * scale) for total in cumulative]
    return map_pixels(values, mapping.__getitem__)


def match_distribution(values, distribution):
    edges = [0, *(index + 0.5 for index in range(255)), 255]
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
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("Could not compute the probability between 0 and 255 for the given parameters.")

    mapping = [0] * 256
    before = 0
    for intensity, count in enumerate(histogram(values)):
        if count == 0:
            continue
        rank = (before + int(count) / 2) / values.size
        probability = low + (1 - rank if descending else rank) * mass
        mapped = quantile(probability)
        if not math.isfinite(mapped):
            raise ValueError("Could not compute finite quantiles for the given parameters.")
        mapping[intensity] = level(mapped)
        before += int(count)
    target = [abs(right - left) / mass for left, right in zip(edge_probabilities, edge_probabilities[1:])]
    return map_pixels(values, mapping.__getitem__), target
