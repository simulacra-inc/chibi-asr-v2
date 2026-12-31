"""What the README's figures share: a page rendered into assets/ by headless Chrome (CHROME, or its macOS location),
and a model's size from the parameters the tables give."""
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def size(params):
    return float(params[:-1]) * {"M": 1e6, "B": 1e9}[params[-1]]


def millions(params):
    """A parameter count as the tables and figures write it, in millions: 629.0M stays, 2.15B is 2,150M."""
    return params if params.endswith("M") or params == "API" else f"{size(params) / 1e6:,.0f}M"


def screenshot(page, name, width, height, *flags):
    """The HTML `page` rendered at twice `width` x `height` into assets/`name` -> Chrome's finished process."""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "figure.html"
        source.write_text(page)
        out = ROOT / "assets" / name
        run = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                              f"--window-size={width},{height}", *flags, f"--screenshot={out}", source.as_uri()],
                             check=True, capture_output=True, text=True)
    print("wrote", out)
    return run
