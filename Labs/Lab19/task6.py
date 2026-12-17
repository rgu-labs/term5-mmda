from common import compare


def transform(count, area):
    return count > area // 2


if __name__ == "__main__":
    compare("task6.png", transform)
