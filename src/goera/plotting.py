"""Shared figure style: CVD-validated palette, recessive chrome, N annotation, PNG+PDF export.

Palette: slots 1-3 of the dataviz reference categorical palette (validated all-pairs for CVD).
Era colours are fixed by entity (pre = slot 1, post = slot 2, transition = slot 3) and never cycled.
No dual y-axes anywhere.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

# categorical (fixed order)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
ERA_COLORS = {"pre": BLUE, "post": ORANGE, "transition": AQUA}
# chrome & ink
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
NEUTRAL = "#efefef"
# sequential (one hue, light -> dark) and diverging (blue <-> red, grey midpoint)
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
DIV_CMAP = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#6aabf1", NEUTRAL, "#f08a8a", "#c42f30"])
HATCH_COLOR = "#9c9c9c"


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=[BLUE, ORANGE, AQUA]),
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "pdf.fonttype": 42,
    })


def save(fig: plt.Figure, name: str, figdir: Path) -> list[Path]:
    """Save as 300-dpi PNG and PDF; returns the written paths.

    Paper style (default): figure-level texts - the suptitle and fig.text footnotes - are removed,
    because the captions of the report describe each figure. Set GOERA_FIG_TITLES=1 to keep them."""
    import os

    if os.environ.get("GOERA_FIG_TITLES", "0") != "1":
        for t in list(fig.texts):
            t.remove()
        fig._suptitle = None
    figdir.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("png", "pdf"):
        p = figdir / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        out.append(p)
    plt.close(fig)
    return out


def add_n(ax: plt.Axes, text: str, loc: str = "upper left") -> None:
    """Annotate sample size (required on every figure)."""
    xy = {"upper left": (0.01, 0.99, "left", "top"), "upper right": (0.99, 0.99, "right", "top"),
          "lower left": (0.01, 0.01, "left", "bottom"), "lower right": (0.99, 0.01, "right", "bottom")}[loc]
    ax.text(xy[0], xy[1], text, transform=ax.transAxes, ha=xy[2], va=xy[3], fontsize=8, color=INK2)


def era_spans(ax: plt.Axes, eras: dict, alpha: float = 0.06) -> None:
    """Light background wash marking the pre / transition / post year ranges."""
    for key in ("pre", "transition", "post"):
        if key in eras and eras[key] is not None:
            lo, hi = eras[key]
            ax.axvspan(lo - 0.5, hi + 0.5, color=ERA_COLORS[key], alpha=alpha, lw=0, zorder=0)


def vline_2016(ax: plt.Axes) -> None:
    ax.axvline(2016, color=INK2, lw=0.8, zorder=1)
    ax.text(2016, 1.0, " AlphaGo (2016)", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
            fontsize=7.5, color=INK2)


def binary_cmap() -> ListedColormap:
    return ListedColormap([NEUTRAL, BLUE])


def heatmap_hatched(ax: plt.Axes, Z, xs, ys, cmap, norm=None, hatch_mask=None, cbar_label: str = "",
                    fig: plt.Figure | None = None):
    """Year x depth heatmap. Z has shape (len(ys), len(xs)); cells where hatch_mask is True are
    hatched (unreliable) and drawn on a neutral fill so they read as excluded."""
    import numpy as np
    from matplotlib.patches import Rectangle

    Z = np.asarray(Z, float)
    xe = np.r_[np.asarray(xs) - 0.5, xs[-1] + 0.5]
    ye = np.r_[np.asarray(ys) - 0.5, ys[-1] + 0.5]
    Zm = np.ma.masked_where(hatch_mask, Z) if hatch_mask is not None else Z
    ax.set_facecolor(NEUTRAL)
    mesh = ax.pcolormesh(xe, ye, Zm, cmap=cmap, norm=norm, shading="flat", edgecolors="white", linewidth=0.3)
    if hatch_mask is not None:
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                if hatch_mask[i, j]:
                    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, hatch="////",
                                           edgecolor=HATCH_COLOR, lw=0))
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(ye[-1], ye[0])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = (fig or ax.figure).colorbar(mesh, ax=ax, pad=0.015, fraction=0.035)
    cb.set_label(cbar_label, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    return mesh


def boundary_line(ax: plt.Axes, x: float = 2015.5, label: bool = True) -> None:
    """Vertical marker between 2015 and 2016 (AlphaGo vs Lee Sedol, March 2016)."""
    ax.axvline(x, color=INK, lw=0.9, zorder=3)
    if label:
        ax.text(x, 1.0, " 2016", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                fontsize=7.5, color=INK2)
