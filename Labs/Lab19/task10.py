import numpy as np

from common import save, windows


def task():
    image = np.full((100, 160), 0.9)
    for x in range(20, 150, 30):
        image[15:85, x:x + 5] = 0.01
    blocks = windows(image, 3)
    arithmetic = blocks.mean(axis=(-2, -1))
    geometric = np.exp(np.log(blocks).mean(axis=(-2, -1)))
    save("task10.png", [("Original", image), ("Arithmetic", arithmetic),
                        ("Geometric", geometric)])
    for data in (image, arithmetic, geometric):
        print(np.round(data[50, 18:27], 3))


if __name__ == "__main__":
    task()
