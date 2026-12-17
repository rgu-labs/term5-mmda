from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    for number in range(1, 12):
        run_path(str(Path(__file__).with_name(f"task{number}.py")), run_name="__main__")
