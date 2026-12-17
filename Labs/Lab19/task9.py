from common import compare


def transform(count, area):
    return 0.5 * (count > 0) + 0.5 * (count == area)


if __name__ == "__main__":
    compare("task9.png", transform)
