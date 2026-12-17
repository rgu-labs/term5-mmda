from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from numpy.lib.stride_tricks import sliding_window_view


OUTPUT = Path(__file__).parent / "images"


def stripes():
    image = np.zeros((250, 239), dtype=np.uint8)
    for x in range(20, 213, 24):
        image[20:230, x:x + 7] = 1
    return image


def windows(image, size):
    padded = np.pad(image, size // 2, mode="edge")
    return sliding_window_view(padded, (size, size))


def save(name, panels):
    height, width = panels[0][1].shape
    sheet = Image.new("L", (len(panels) * width, height + 24), 255)
    draw = ImageDraw.Draw(sheet)
    for i, (title, data) in enumerate(panels):
        pixels = np.rint(255 * data.astype(float)).clip(0, 255).astype("uint8")
        sheet.paste(Image.fromarray(pixels), (i * width, 24))
        draw.text((i * width + 4, 4), title, fill=0)
    OUTPUT.mkdir(exist_ok=True)
    sheet.save(OUTPUT / name)


def compare(name, transform):
    source = stripes()
    panels = [("Original", source)]
    for size in (3, 7, 9):
        count = windows(source, size).sum(axis=(-2, -1), dtype=int)
        panels.append((f"{size} x {size}", transform(count, size ** 2)))
    save(name, panels)
