import numpy as np

from common import save, windows


def contraharmonic(image, q):
    blocks = windows(image, 3)
    positive = np.maximum(blocks, 1e-12)
    weights = positive ** q
    result = (blocks * weights).sum(axis=(-2, -1)) / weights.sum(axis=(-2, -1))
    if q < 0:
        result[blocks.min(axis=(-2, -1)) == 0] = 0
    return result


def task():
    rng = np.random.default_rng(19)
    mask = rng.random((100, 160)) < 0.03
    for name, impulse in (("pepper", 0), ("salt", 1)):
        image = np.full(mask.shape, 0.35)
        image[mask] = impulse
        save(f"task11-{name}.png", [(name, image),
             ("Q = 1.5", contraharmonic(image, 1.5)),
             ("Q = -1.5", contraharmonic(image, -1.5))])


if __name__ == "__main__":
    task()
