import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

BLUE, ORANGE, GREEN, GREY = "#2f6fb5", "#e07b39", "#3a9e6f", "#8c8c8c"
INK, MUTED, GRID = "#222222", "#555555", "#e6e6e6"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "normal",
    "axes.titlelocation": "left", "axes.titlepad": 10,
    "legend.frameon": False, "legend.fontsize": 9,
    "lines.linewidth": 1.8, "lines.markersize": 6,
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print(f"saved figures/{name}")


def save_results(name: str, payload: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(payload, indent=2, default=float))
    print(f"saved results/{name}")


def season_label(season: int) -> str:
    return f"{season}-{str(season + 1)[-2:]}"


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:  # Wilson score interval
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def draw_half_court(ax, color=GREY, lw=0.8) -> None:  # FIBA half court in metres, basket at (0, 0)
    from matplotlib.patches import Arc, Circle, Rectangle

    base = -1.575  # baseline sits 1.575 m behind the basket centre
    ax.add_patch(Rectangle((-7.5, base), 15, 14, fill=False, ec=color, lw=lw))
    ax.add_patch(Rectangle((-2.45, base), 4.9, 5.8, fill=False, ec=color, lw=lw))
    ax.add_patch(Circle((0, 0), 0.225, fill=False, ec=color, lw=lw))
    ax.plot([-0.9, 0.9], [-0.375, -0.375], color=color, lw=lw)
    ax.add_patch(Arc((0, base + 5.8), 3.6, 3.6, theta1=0, theta2=180, ec=color, lw=lw))
    corner_x = 6.6  # 3pt corners 0.9 m from the sideline
    corner_y = np.sqrt(6.75**2 - corner_x**2)
    angle = np.degrees(np.arctan2(corner_y, corner_x))
    ax.plot([-corner_x, -corner_x], [base, corner_y], color=color, lw=lw)
    ax.plot([corner_x, corner_x], [base, corner_y], color=color, lw=lw)
    ax.add_patch(Arc((0, 0), 13.5, 13.5, theta1=angle, theta2=180 - angle, ec=color, lw=lw))
    ax.set_xlim(-7.7, 7.7)
    ax.set_ylim(base - 0.2, 12.6)
    ax.set_aspect("equal")
    ax.axis("off")
