from itertools import accumulate
import numpy as np


def brightness(source):
    rgb = source.convert("RGB")
    gray = bytearray(source.width * source.height)
    for index, (red, green, blue) in enumerate(rgb.getdata()):
        gray[index] = (19595 * red + 38470 * green + 7471 * blue + 32768) >> 16
    return np.frombuffer(gray, dtype=np.uint8).reshape(source.height, source.width)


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


def equalize(values):
    counts = histogram(values)
    cumulative = list(accumulate(int(count) for count in counts))
    first = next(total for total in cumulative if total)
    if first == values.size:
        return values.copy()
    scale = 255 / (values.size - first)
    mapping = [level((total - first) * scale) for total in cumulative]
    return map_pixels(values, mapping.__getitem__)
