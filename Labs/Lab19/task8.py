from common import compare


def transform(count, area):
    trim = 1
    return (count - trim).clip(0, area - 2 * trim) / (area - 2 * trim)


if __name__ == "__main__":
    compare("task8.png", transform)
