"""The paper's three figure styles, its colours, and how each style saves.

    toy       trap and two-pattern panels: DejaVu Serif 11/14 pt; 300 dpi, tight box, transparent
    nn        network figures: Computer Modern 9 pt; 150 dpi, tight box, 0.02 in pad
    hopfield  associative-memory figures: Computer Modern 9 pt; 300 dpi, full canvas

Computer Modern is matplotlib's own cmr10, so no TeX installation is needed. Draw and save
inside `with style.nn(): ...`; saving writes figures/<name>.pdf and .png, closes the figure
and, in a notebook, shows the PNG.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt

# fontTools reports cmr10's header timestamps while embedding it in a PDF; harmless.
logging.getLogger("fontTools").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

BLUE, GREEN, GREY = "#1f6feb", "#0b8a3d", "#57606a"
DARK, MAGENTA, ORANGE = "#24292f", "#b63679", "#eb6834"

TOY_RC = {"font.size": 11, "axes.labelsize": 14, "xtick.labelsize": 11,
          "ytick.labelsize": 11, "font.family": "serif", "mathtext.fontset": "cm",
          "axes.linewidth": 0.9}

NN_RC = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.0,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 100,
}

HOPFIELD_RC = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "axes.titleweight": "normal", "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.0,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
    "xtick.color": "black", "ytick.color": "black",
    "legend.frameon": False, "figure.dpi": 130, "savefig.dpi": 300,
}


def toy():
    return plt.rc_context(TOY_RC)


def nn():
    return plt.rc_context(NN_RC)


def hopfield():
    return plt.rc_context(HOPFIELD_RC)


def _figures():
    FIGURES.mkdir(exist_ok=True)
    return FIGURES


def _done(fig, png, dpi):
    """Close the figure; in a notebook, show the saved PNG at its print size (100 px per
    inch), embedded at 1.5 times that resolution."""
    plt.close(fig)
    try:
        from IPython import get_ipython
        from IPython.display import Image, display
    except ImportError:
        return
    if get_ipython() is None:
        return
    import io
    from PIL import Image as PILImage
    img = PILImage.open(png)
    width = img.size[0] * 100 // dpi
    small = img.resize((int(1.5 * width), int(1.5 * width * img.size[1] / img.size[0])),
                       PILImage.LANCZOS)
    buf = io.BytesIO()
    small.save(buf, format="PNG", optimize=True)
    display(Image(data=buf.getvalue(), width=width))


def save_toy(fig, name):
    out = _figures()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", transparent=True)
    _done(fig, out / f"{name}.png", 300)


def save_nn(fig, name):
    out = _figures()
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=150)
    _done(fig, out / f"{name}.png", 150)


def save_hopfield(fig, name):
    out = _figures()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    _done(fig, out / f"{name}.png", 300)
