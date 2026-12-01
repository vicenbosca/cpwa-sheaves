"""fig_hopfield_gray_examples: retrievals of the grayscale (MNIST) and RGB (CIFAR-10) central
units. Rows are cues; columns the stored image, the cue, the image the hidden code reports
after phase 1 (z U + b, the cue held fixed) and the pixels at the end of phase 2."""

from __future__ import annotations

import matplotlib.pyplot as plt

from .. import style

BLOCKS = ("mnist14", "cifar16")
BLOCK_TITLES = dict(mnist14="MNIST", cifar16="CIFAR-10")
HEADS = ("stored", "cue", "phase 1", "phase 2")
TITLE_H = 0.17
# the width of the two diagrams above it in the paper (2 x 8.1 units x 0.8153 cm)
TARGET_W = 2 * 8.1 * 0.8153 / 2.54
LABEL_W, GAP, BLOCK_GAP, TOP, BOTTOM, RIGHT = 0.80, 0.04, 0.24, 0.19, 0.02, 0.02
TILE = (TARGET_W - LABEL_W - 6 * GAP - BLOCK_GAP - RIGHT) / 8


def tile(ax, x, rows, cols, d):
    img = x.reshape(rows, cols, d)
    if d == 1:
        ax.imshow(img[..., 0].numpy(), cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
    else:
        ax.imshow(((img + 1) / 2).clamp(0, 1).numpy(), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)


def examples(rows, name="fig_hopfield_gray_examples", out=None):
    """`rows`: dicts with library, family, label (two lines), lib (the Library) and images
    (stored, cue, phase 1, phase 2), in the figure's order; one block of columns per
    library."""
    per_block = max(sum(1 for r in rows if r["library"] == bl) for bl in BLOCKS)
    W = LABEL_W + 8 * TILE + 6 * GAP + BLOCK_GAP + RIGHT
    Hh = TOP + per_block * TILE + (per_block - 1) * GAP + BOTTOM + TITLE_H
    with style.hopfield():
        fig = plt.figure(figsize=(W, Hh))
        for row in rows:
            name_ = row["library"]
            bl = BLOCKS.index(name_)
            mine = [r for r in rows if r["library"] == name_]
            rr = mine.index(row)
            y = Hh - TOP - TITLE_H - (rr + 1) * TILE - rr * GAP
            x_block = LABEL_W + bl * (4 * TILE + 3 * GAP + BLOCK_GAP)
            lib = row["lib"]
            for j, img in enumerate(row["images"]):
                ax = fig.add_axes([(x_block + j * (TILE + GAP)) / W, y / Hh, TILE / W, TILE / Hh])
                tile(ax, img, lib.rows, lib.cols, lib.d)
                if rr == 0:
                    ax.set_title(HEADS[j], fontsize=8, pad=2)
            if rr == 0:
                span = 4 * TILE + 3 * GAP                  # a spanning title with a rule under it
                yt = Hh - 0.09
                fig.text((x_block + span / 2) / W, yt / Hh, BLOCK_TITLES[name_], ha="center",
                         va="center", fontsize=8)
                fig.add_artist(plt.Line2D([x_block / W, (x_block + span) / W],
                                          [(yt - 0.08) / Hh, (yt - 0.08) / Hh], lw=0.4,
                                          color="black"))
            if bl == 0:
                fig.text((LABEL_W - 0.07) / W, (y + TILE / 2) / Hh, "\n".join(row["label"]),
                         ha="right", va="center", fontsize=8, linespacing=1.25)
        style.save_hopfield(fig, name, out)
    return W, Hh
