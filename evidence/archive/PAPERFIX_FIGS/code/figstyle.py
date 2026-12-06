"""Print-size scientific figure style, checks, and deterministic export."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text
from matplotlib.transforms import blended_transform_factory
import numpy as np

from shared import CODE, OUT, provenance

MIN_FONT = 7
WIDTHS = {"single": 3.5, "double": 7.16}
DPI = 600
DATE = datetime(2000, 1, 1, tzinfo=timezone.utc)
COLOR = {
    "ppo": "#2166a8", "pid": "#287c50", "bayes": "#a54d15", "noctrl": "#50565f",
    "rabi": "#1b6788", "dither": "#864d9a", "ramsey_iq": "#88701b",
    "frozen": "#2166a8", "retrained": "#a54216",
    "nominal": "#007873", "stressed": "#854580",
    "one_factor": "#007873", "joint": "#854580", "feature_original": "#2166a8", "feature_aligned": "#a54216", "truth": "#4a4d52", "paper": "#1c242a", "grid": "#dfe3e6",
}
MARKER = {"ppo": "o", "pid": "^", "bayes": "s", "noctrl": "x",
          "rabi": "o", "dither": "s", "ramsey_iq": "^", "nominal": "o", "stressed": "s",
          "frozen": "o", "retrained": "s", "one_factor": "o", "joint": "s"}
STYLES = ("-", "--", "-.", ":", (0, (4, 1, 1, 1, 1, 1)))
SEQUENTIAL = ("#1b6788", "#874595", "#a45214", "#397348", "#4d4f58")
DIVERGE = LinearSegmentedColormap.from_list(
    "ppo-minus-baseline", ["#954710", "#e5a24c", "#fbfaf7", "#a8b8d8", "#2c4785"]
)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": MIN_FONT, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.titlesize": 8, "axes.labelsize": MIN_FONT, "legend.fontsize": MIN_FONT,
    "xtick.labelsize": MIN_FONT, "ytick.labelsize": MIN_FONT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": COLOR["grid"],
    "grid.linewidth": .55, "axes.linewidth": .6, "axes.labelcolor": COLOR["paper"],
    "text.color": COLOR["paper"], "xtick.color": COLOR["paper"], "ytick.color": COLOR["paper"],
    "xtick.major.size": 2.7, "ytick.major.size": 2.7,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "savefig.facecolor": "white", "legend.frameon": False, "legend.handlelength": 2.2,
})


@dataclass(frozen=True)
class Meta:
    endpoint: str
    engine: str
    probe: str
    seeds: str
    budget: str

    def text(self):
        return (f"Endpoint {self.endpoint}  ·  Engine {self.engine}  ·  Probe {self.probe}"
                f"  ·  Model seeds {self.seeds}  ·  Budget {self.budget}")


def figure(title, rows, cols, height, kind="double", *, ratios=None, sharex=False, sharey=False):
    fig = plt.figure(figsize=(WIDTHS[kind], height), layout="constrained")
    fig.get_layout_engine().set(w_pad=.04, h_pad=.033)
    fig.suptitle(title, fontsize=11 if kind == "double" else 10, weight="bold")
    grid = fig.add_gridspec(rows + 1, cols, height_ratios=[*(ratios or [1] * rows), (.68 if kind == "single" else .45) / height * rows])
    axes = np.empty((rows, cols), dtype=object)
    for i, j in np.ndindex(axes.shape):
        axes[i, j] = fig.add_subplot(grid[i, j],
                                     sharex=axes[0, j] if sharex and i else None,
                                     sharey=axes[i, 0] if sharey and j else None)
    foot = fig.add_subplot(grid[-1, :])
    foot.set_axis_off()
    return fig, axes, foot


def panel(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left", fontweight="semibold")


def common_ylim(axes, data, pad=.06):
    values = np.array(data, float).ravel()
    values = values[np.isfinite(values)]
    if not values.size:
        raise ValueError("No finite data for axis range")
    lo, hi = values.min(), values.max()
    gap = max((hi - lo) * pad, np.finfo(float).eps)
    for ax in axes:
        ax.set_ylim(lo - gap, hi + gap)


def reference(ax, axis="y", zero=0):
    (ax.axhline if axis == "y" else ax.axvline)(
        zero, color=COLOR["truth"], ls="--", lw=.75, alpha=.8, zorder=1
    )


def errorbars(ax, x, center, lo, hi, color, symbol="o", horizontal=False, **kwargs):
    x, center, lo, hi = map(np.asarray, (x, center, lo, hi))
    assert np.all(lo <= hi)
    if horizontal:
        ax.hlines(x, lo, hi, color=color, linewidth=1.0)
        ax.plot(center, x, linestyle="none", marker=symbol, color=color, markersize=4.2, **kwargs)
    else:
        ax.vlines(x, lo, hi, color=color, linewidth=1.0)
        ax.plot(x, center, linestyle="none", marker=symbol, color=color, markersize=4.2, **kwargs)


def entity(method):
    method = str(method).lower()
    if method.startswith("rl") or "ppo" in method:
        return "ppo"
    for key in ("pid", "bayes", "noctrl"):
        if key in method:
            return key
    return "noctrl"


def contrast_ink(color):
    foreground = np.asarray(matplotlib.colors.to_rgb(COLOR["paper"]))
    background = np.asarray(color[:3])
    luminance = np.array([.2126, .7152, .0722])
    pair = np.stack([foreground, background])
    linear = np.where(pair <= .04045, pair / 12.92, ((pair + .055) / 1.055) ** 2.4)
    dark, surface = linear @ luminance
    contrast_dark = (surface + .05) / (dark + .05)
    contrast_white = 1.05 / (surface + .05)
    return "white" if contrast_white > contrast_dark else COLOR["paper"]


def probe_label(probe):
    from shared import SHORT
    return SHORT.get(probe, probe.replace("_", " "))


def rendered_text(fig):
    output = list(fig.texts)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        output.extend([ax.title, ax._left_title, ax._right_title, *ax.texts])
        if ax.axison:
            for dim in (ax.xaxis, ax.yaxis):
                output.extend([dim.label, dim.offsetText])
                for tick in dim._update_ticks():
                    output.extend([tick.label1, tick.label2])
        legend = ax.get_legend()
        if legend is not None:
            output.extend([legend.get_title(), *legend.get_texts()])
    for legend in fig.legends:
        output.extend([legend.get_title(), *legend.get_texts()])
    return [t for t in output if isinstance(t, Text) and t.get_visible() and t.get_text().strip()]


def check_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    found, boxes = [], []
    tolerance_px = .55
    for text in rendered_text(fig):
        bbox = text.get_window_extent(renderer)
        found.append({"text": text.get_text(), "font_pt": text.get_fontsize()})
        if min(bbox.x0, bbox.y0) < -tolerance_px or bbox.x1 > width+tolerance_px or bbox.y1 > height+tolerance_px:
            raise ValueError(f"Out-of-canvas text {text.get_text()!r} at {bbox.bounds}, page {(width, height)}")
        boxes.append((text, bbox))
    for (a, abox), (b, bbox) in combinations(boxes, 2):
        dx = min(abox.x1, bbox.x1) - max(abox.x0, bbox.x0)
        dy = min(abox.y1, bbox.y1) - max(abox.y0, bbox.y0)
        if dx > tolerance_px and dy > tolerance_px:
            raise ValueError(f"Overlapping text {a.get_text()!r} and {b.get_text()!r}")
    smallest = min(t["font_pt"] for t in found)
    if smallest < MIN_FONT:
        raise ValueError(f"Smallest rendered font is {smallest:g} pt")
    return {"minimum_font_pt": smallest, "text_count": len(found), "out_of_canvas": 0, "overlaps": 0,
            "print_width_in": float(fig.get_figwidth()), "print_height_in": float(fig.get_figheight())}


def save(fig, footer, stem, caption, meta, script, inputs, claims, description, checks=None):
    line_width = int(fig.get_figwidth() * 15.4)
    wrapped = textwrap.fill(meta.text(), line_width, break_long_words=False, break_on_hyphens=False)
    footer_transform = blended_transform_factory(fig.transFigure, footer.transAxes)
    footer_text = footer.text(.5, .05, wrapped, va="bottom", ha="center", transform=footer_transform)
    footer_text.set_in_layout(False)
    audit = check_layout(fig) | (checks or {})
    records = {"description": description, "claims_register_rows": claims,
               "figure_metadata": asdict(meta), "visual_qa": audit}
    report = OUT / "captions" / f"{stem}.txt"
    report.write_text(caption.strip() + "\n\n" + meta.text() + ".\n", encoding="utf-8")
    provenance(report, script, [*inputs, CODE / "figstyle.py"], records)
    for suffix in ("png", "pdf"):
        p = OUT / "figures" / f"{stem}.{suffix}"
        metadata = {"Creator": "PAPERFIX_FIGS", "Title": stem}
        if suffix == "pdf":
            metadata.update(CreationDate=DATE, ModDate=DATE)
        fig.savefig(p, dpi=DPI, metadata=metadata)
        provenance(p, script, [*inputs, CODE / "figstyle.py"], records)
    plt.close(fig)
    print(stem, audit["minimum_font_pt"], audit["print_width_in"], flush=True)

