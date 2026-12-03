import argparse
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def parser_for(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("image", type=Path, help="Path to a PNG or JPEG image")
    return parser


def threshold_value(value):
    number = int(value)
    if not 0 <= number <= 255:
        raise argparse.ArgumentTypeError("threshold must be between 0 and 255")
    return number


def finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a finite number")
    return number


def positive_number(value):
    number = finite_number(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def run(parser, task):
    args = parser.parse_args()
    try:
        with Image.open(args.image, formats=("PNG", "JPEG")) as source:
            task(args, source)
        plt.show()
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


def brightness(source):
    return np.asarray(source.convert("L"))


def display_image(source):
    has_alpha = any(band.upper() == "A" for band in source.getbands())
    return source.convert("RGBA" if has_alpha or "transparency" in source.info else "RGB")


def levels(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def histogram(values):
    return np.bincount(values.ravel(), minlength=256)


def figure(rows, columns, title, size):
    try:
        from tkinter import TclError
    except ImportError as error:
        raise RuntimeError("Matplotlib requires Tk (the tkinter module) to open a window.") from error
    try:
        matplotlib.use("TkAgg")
        window, axes = plt.subplots(rows, columns, squeeze=False, figsize=size, layout="constrained")
    except (ImportError, TclError) as error:
        raise RuntimeError(f"Could not open a Tk window. Check that Tk and a graphical session are available. {error}") from error
    if window.canvas.manager is not None:
        window.canvas.manager.set_window_title(title)
    return axes


def show_image(axis, image, title):
    axis.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axis.set_title(title)
    axis.set_axis_off()


def show_histogram(axis, values, title, target=None):
    counts = histogram(values)
    if target is not None:
        counts = counts / values.size
        axis.plot(target, color="tab:orange", label="Target distribution", zorder=3)
        axis.legend()
    axis.bar(np.arange(256), counts, width=1)
    axis.set(xlim=(-0.5, 255.5), title=title, xlabel="Brightness",
             ylabel="Probability" if target is not None else "Pixel count")
