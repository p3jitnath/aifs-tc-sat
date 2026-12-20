"""Render the correction workflow and wind error panels for the 2023 experiment."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

INPUT = Path(__file__).resolve().parent / "data"
DATA = json.loads((INPUT / "audited_results.json").read_text())
FIGURE_DIR = Path("outputs/workshop")
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
}
MODEL_COLOURS = ("#E66101", "#4C78A8", "#4C956C")
MODEL_LABELS = ("AIFS-TC baseline", "Fix-only correction", "Full correction")


def _save(figure: plt.Figure, name: str) -> None:
    """Write the vector artwork and a raster preview.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Complete plot with labels and legend.
    name : str
        File stem under the figure output directory.
    """
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(FIGURE_DIR / f"{name}.{extension}", dpi=300)
    plt.close(figure)


def workflow() -> None:
    """Assemble the original AL082023 panels and vector workflow annotations."""
    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=(964 / 72, 283 / 72))
        figure.subplots_adjust(0, 0, 1, 1)
        axis.set(xlim=(0, 964), ylim=(283, 0))
        axis.set_axis_off()
        maps = plt.imread(INPUT / "sample_forecast_revision.png")
        for left, right, x, y, width in (
            (0, 735, 17, 3, 122),
            (735, 1460, 193, 126, 90),
            (1460, 2194, 819, 3, 122),
        ):
            panel = maps[:, left:right].copy()
            # Remove the original a, b, c panel letters from the upper margins.
            panel[:175, :112] = 1
            height = width * panel.shape[0] / panel.shape[1]
            axis.imshow(panel, extent=(x, x + width, y + height, y))
        strip = plt.imread(INPUT / "sample_satellite_inputs.png")
        axis.imshow(strip[73:], extent=(390, 612, 276, 204))
        for x, y, width, label in (
            (150, 59, 97, "AIFS-TC anchor\nforecast"),
            (288, 59, 104, "Causal event\nselector"),
            (447, 59, 104, "Set Encoder"),
            (585, 59, 97, "Residual\ncorrection"),
            (716, 59, 97, "Reissued\nforecast"),
            (288, 156, 104, "Operational\nfixes"),
            (447, 156, 104, "GEO / PMW /\nSAR events"),
        ):
            axis.add_patch(
                FancyBboxPatch(
                    (x, y),
                    width,
                    41,
                    boxstyle="round,pad=0,rounding_size=6",
                    linewidth=1.1,
                    edgecolor="red",
                    facecolor="white",
                )
            )
            axis.text(x + width / 2, y + 20.5, label, ha="center", va="center", fontsize=10)
        for start, end in ((247, 288), (392, 447), (551, 585), (682, 716)):
            axis.arrow(
                start,
                79.5,
                end - start,
                0,
                width=0.65,
                head_width=6,
                head_length=6,
                length_includes_head=True,
                color="black",
            )
        for x in (340, 499):
            axis.arrow(
                x,
                156,
                0,
                -56,
                width=0.65,
                head_width=6,
                head_length=6,
                length_includes_head=True,
                color="black",
            )
        _save(figure, "flow-diagram")


def accuracy_by_lead() -> None:
    """Plot overall and RI-positive wind accuracy by lead from reissue."""
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(4.125, 2.15), constrained_layout=True)
        leads = list(DATA["by_lead_hours"])
        x = np.arange(len(leads))
        series = ("aifs_tc", "fix_only", "full")
        bar_width = 0.24
        for axis, suffix in zip(axes, ("wind_mae_kt", "ri_wind_mae_kt"), strict=True):
            for series_index, (name, colour, label) in enumerate(
                zip(series, MODEL_COLOURS, MODEL_LABELS, strict=True)
            ):
                estimates = np.array(
                    [DATA["by_lead_hours"][lead][f"{name}_{suffix}"] for lead in leads]
                )
                intervals = np.array(
                    [DATA["by_lead_ci_95"][lead][f"{name}_{suffix}"] for lead in leads]
                )
                axis.bar(
                    x + (series_index - 1) * bar_width,
                    estimates,
                    width=bar_width,
                    yerr=np.vstack((estimates - intervals[:, 0], intervals[:, 1] - estimates)),
                    color=colour,
                    edgecolor=colour,
                    linewidth=0.7,
                    capsize=2.5,
                    error_kw={"elinewidth": 0.8, "capthick": 0.8},
                    label=label,
                )
            axis.set_xticks(x, leads)
            axis.set_xlabel("Lead from reissue (h)")
            axis.set_ylim(bottom=0)
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Wind MAE (kt)")
        axes[1].set_ylabel("RI-positive wind MAE (kt)")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
        for panel, axis in enumerate(axes):
            axis.text(
                -0.16,
                1.02,
                chr(ord("a") + panel),
                transform=axis.transAxes,
                fontsize=10,
                fontweight="bold",
                va="bottom",
            )
        _save(figure, "accuracy_by_lead")


if __name__ == "__main__":
    workflow()
    accuracy_by_lead()
