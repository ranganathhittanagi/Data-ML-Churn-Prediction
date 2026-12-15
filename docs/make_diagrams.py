"""Draw the diagrams used in process.md.

Run from the project folder:  python docs/make_diagrams.py
Writes docs/images/architecture.png, training_recipe.png and jobs.png. Needs only matplotlib.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).parent / "images"
INK, INK_2, SURFACE = "#191919", "#666666", "#ffffff"

# Fill and border per kind of node. Text always uses the ink colors.
STYLES = {
    "source": ("#ffffff", "#9e9e9e"),
    "bronze": ("#f6e6d6", "#a0522d"),
    "silver": ("#eef1f3", "#78909c"),
    "gold": ("#fdf3cf", "#b8860b"),
    "ml": ("#e3eefc", "#257de0"),
    "gate": ("#fde9df", "#f47230"),
    "consume": ("#e6f4ea", "#2e7d32"),
}
LEGEND = [
    ("source", "Source / storage"),
    ("bronze", "Bronze"),
    ("silver", "Silver"),
    ("gold", "Gold"),
    ("ml", "ML training and registry"),
    ("gate", "Quality gate (notebook 10)"),
    ("consume", "Consumption"),
]


def new_figure(width: float, height: float):
    fig = plt.figure(figsize=(width, height), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def box(ax, x, y, title, subtitle="", kind="ml", w=1.9, h=0.95, tag=""):
    """A rounded node centred on (x, y). Returns its bounds for arrows."""
    fill, edge = STYLES[kind]
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=fill,
            edgecolor=edge,
            linewidth=2 if kind == "gate" else 1.4,
            linestyle="-" if kind != "gate" else (0, (4, 2)),
            zorder=2,
        )
    )
    if subtitle:
        ax.text(
            x,
            y + 0.14,
            title,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=INK,
            zorder=3,
        )
        ax.text(
            x,
            y - 0.17,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.5,
            color=INK_2,
            zorder=3,
            linespacing=1.2,
        )
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK, zorder=3)
    if tag:  # notebook number, top-left corner
        ax.text(
            x - w / 2 + 0.08,
            y + h / 2 - 0.08,
            tag,
            ha="left",
            va="top",
            fontsize=7.5,
            color=edge,
            fontweight="bold",
            zorder=3,
        )
    return {"l": (x - w / 2, y), "r": (x + w / 2, y), "t": (x, y + h / 2), "b": (x, y - h / 2)}


def arrow(ax, start, end, label="", dashed=False, label_offset=(0, 0.13), rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            color=INK_2,
            linewidth=1.3,
            linestyle=(0, (4, 3)) if dashed else "-",
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=2,
            shrinkB=2,
            zorder=1,
        )
    )
    if label:
        mx, my = (start[0] + end[0]) / 2 + label_offset[0], (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=INK_2,
            zorder=3,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1},
        )


def polyline_arrow(ax, points, label="", label_at=1, dashed=False):
    """An elbow connector through `points`, with the arrowhead on the last segment."""
    style = (0, (4, 3)) if dashed else "-"
    for a, b in zip(points[:-2], points[1:-1], strict=True):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK_2, linewidth=1.3, linestyle=style, zorder=1)
    arrow(ax, points[-2], points[-1], dashed=dashed)
    if label:
        (x1, y1), (x2, y2) = points[label_at], points[label_at + 1]
        ax.text(
            (x1 + x2) / 2,
            (y1 + y2) / 2 + 0.1,
            label,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=INK_2,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1},
            zorder=3,
        )


def lane(ax, x, y, w, h, label, label_x=None):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#f7f7f7", edgecolor="none", zorder=0))
    ax.text(
        label_x or x + 0.15,
        y + h - 0.15,
        label,
        ha="left",
        va="top",
        fontsize=10,
        color=INK_2,
        fontweight="bold",
    )


def legend(ax, x, y, kinds):
    for kind, text in kinds:
        fill, edge = STYLES[kind]
        ax.add_patch(
            FancyBboxPatch(
                (x, y - 0.11),
                0.3,
                0.22,
                boxstyle="round,pad=0.01,rounding_size=0.05",
                facecolor=fill,
                edgecolor=edge,
                linewidth=1.2,
                linestyle=(0, (4, 2)) if kind == "gate" else "-",
            )
        )
        ax.text(x + 0.4, y, text, ha="left", va="center", fontsize=8.5, color=INK)
        x += 0.55 + 0.068 * len(text)


def title(ax, x, y, text, sub=""):
    ax.text(x, y, text, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    if sub:
        ax.text(x, y - 0.38, sub, ha="left", va="top", fontsize=9.5, color=INK_2)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", OUT / name)


def architecture():
    fig, ax = new_figure(16, 8.6)
    title(
        ax,
        0.3,
        8.4,
        "Customer churn prediction: data flow",
        "Notebook numbers in the corners; every table lives in Unity Catalog",
    )

    # Lane 1: data preparation and training
    lane(ax, 0.2, 4.3, 15.6, 3.4, "1 · Data preparation and training")
    csv = box(ax, 1.25, 5.85, "IBM Telco CSV", "public URL", "source", w=1.65)
    vol = box(ax, 3.25, 5.85, "UC Volume", "raw file", "source", w=1.65)
    bronze = box(ax, 5.35, 5.85, "telco_customers_raw", "Bronze · text as-is", "bronze", tag="01")
    s_cust = box(ax, 7.75, 6.7, "telco_customers", "Silver · clean, typed", "silver", tag="03")
    s_inp = box(ax, 7.75, 5.15, "telco_model_input", "Silver · features + split", "silver", tag="03")
    gate1 = box(ax, 10.0, 5.15, "check training data", "stops training if bad", "gate", w=1.85, tag="10")
    lr = box(ax, 12.25, 6.85, "Logistic Regression", "Spark MLlib", "ml", w=2.2, h=0.8, tag="04")
    rf = box(ax, 12.25, 5.95, "Random Forest", "Spark MLlib", "ml", w=2.2, h=0.8, tag="05")
    xgb = box(ax, 12.25, 5.05, "XGBoost", "scikit-learn pipeline", "ml", w=2.2, h=0.8, tag="06")
    mlf = box(
        ax, 14.65, 5.95, "MLflow experiment", "3 runs: metrics, model,\nthreshold", "ml", w=1.85, h=1.05
    )

    arrow(ax, csv["r"], vol["l"])
    arrow(ax, vol["r"], bronze["l"])
    arrow(ax, bronze["r"], s_cust["l"], rad=-0.15)
    arrow(ax, bronze["r"], s_inp["l"], rad=0.15)
    arrow(ax, s_inp["r"], gate1["l"])
    for model in (lr, rf, xgb):
        arrow(ax, gate1["r"], model["l"])
        arrow(ax, model["r"], mlf["l"])

    # Lane 2: selection, scoring and consumption
    lane(ax, 0.2, 1.05, 15.6, 2.7, "2 · Selection, scoring and consumption", label_x=1.85)
    metrics = box(ax, 1.55, 2.25, "telco_model_metrics", "Gold · champion flagged", "gold", tag="07")
    reg = box(ax, 4.15, 2.25, "telco_churn_model", "UC model · @champion", "ml", tag="08")
    pred = box(ax, 6.85, 2.25, "telco_churn_predictions", "Gold · score + risk band", "gold", w=2.1, tag="09")
    gate2 = box(ax, 9.45, 2.25, "check predictions", "alerts if bad", "gate", w=1.85, tag="10")
    dq = box(ax, 11.85, 2.25, "telco_dq_results", "Gold · every check, both gates", "gold", w=2.1, tag="10")
    dash = box(
        ax,
        14.5,
        2.25,
        "AI/BI dashboard",
        "risk, drivers, top 25,\nmodels, data quality",
        "consume",
        w=1.9,
        h=1.05,
    )

    polyline_arrow(
        ax,
        [mlf["b"], (14.65, 4.02), (1.55, 4.02), metrics["t"]],
        label="compare runs: best validation F2",
        label_at=1,
    )
    arrow(ax, metrics["r"], reg["l"])
    arrow(ax, reg["r"], pred["l"])
    arrow(ax, pred["r"], gate2["l"])
    arrow(ax, gate2["r"], dq["l"])
    arrow(ax, dq["r"], dash["l"])
    ax.text(
        6.85,
        1.57,
        "scores current customers from telco_model_input",
        ha="center",
        va="top",
        fontsize=8,
        color=INK_2,
        style="italic",
    )
    ax.text(
        14.5,
        1.57,
        "also reads predictions, metrics\nand Silver customers",
        ha="center",
        va="top",
        fontsize=8,
        color=INK_2,
        style="italic",
    )
    ax.text(
        10.0,
        4.5,
        "results → telco_dq_results",
        ha="center",
        va="center",
        fontsize=8,
        color=INK_2,
        style="italic",
    )

    legend(ax, 0.35, 0.55, LEGEND)
    save(fig, "architecture.png")


def training_recipe():
    fig, ax = new_figure(14, 2.6)
    title(
        ax,
        0.3,
        2.5,
        "The recipe every model follows (notebooks 04, 05, 06)",
        "Same rows, same metrics, same rules, so the three models can be compared fairly",
    )
    steps = [
        ("Train rows (70%)", "3-fold cross-validation,\ngrid search on PR AUC"),
        ("Best settings", "refit on all\ntraining rows"),
        ("Validation rows (15%)", "pick the threshold\nwith the best F2"),
        ("Test rows (15%)", "score once,\nreport only"),
        ("MLflow run", "params, metrics, charts,\nmodel + threshold"),
    ]
    xs = [1.5, 4.25, 7.0, 9.75, 12.5]
    nodes = [box(ax, x, 0.85, t, s, "ml", w=2.3, h=1.15) for x, (t, s) in zip(xs, steps, strict=True)]
    for a, b in zip(nodes, nodes[1:], strict=False):
        arrow(ax, a["r"], b["l"])
    save(fig, "training_recipe.png")


def jobs():
    fig, ax = new_figure(16, 6.6)
    title(
        ax,
        0.3,
        6.45,
        "Orchestration: two Databricks jobs",
        "Serverless jobs compute · one run at a time · no automatic retries · email on failure",
    )

    lane(ax, 0.2, 2.55, 15.6, 3.1, "churn-training · on demand · about 25–50 minutes")
    ingest = box(ax, 1.4, 4.0, "ingest_bronze", "01", "bronze", w=1.8)
    prep = box(ax, 3.7, 4.0, "prepare_silver", "03", "silver", w=1.8)
    gate = box(ax, 6.05, 4.0, "check_training_data", "10 · stage = training_data", "gate", w=2.15)
    t_lr = box(ax, 8.75, 5.05, "train_logistic_regression", "04", "ml", w=2.4, h=0.75)
    t_rf = box(ax, 8.75, 4.15, "train_random_forest", "05", "ml", w=2.4, h=0.75)
    t_xgb = box(ax, 8.75, 3.25, "train_xgboost", "06", "ml", w=2.4, h=0.75)
    comp = box(ax, 11.6, 4.0, "compare_models", "07", "gold", w=1.95)
    reg = box(ax, 14.25, 4.0, "register_champion", "08 · moves @champion", "ml", w=2.0)
    arrow(ax, ingest["r"], prep["l"])
    arrow(ax, prep["r"], gate["l"])
    for t in (t_lr, t_rf, t_xgb):
        arrow(ax, gate["r"], t["l"])
        arrow(ax, t["r"], comp["l"])
    arrow(ax, comp["r"], reg["l"])
    ax.text(
        8.75,
        2.72,
        "the three models train in parallel",
        ha="center",
        va="center",
        fontsize=8,
        color=INK_2,
        style="italic",
    )

    lane(
        ax, 0.2, 0.25, 15.6, 2.0, "churn-inference · weekly schedule (paused by default) · about 5–15 minutes"
    )
    infer = box(ax, 11.6, 1.1, "batch_inference", "09 · loads @champion", "gold", w=2.1)
    gate2 = box(ax, 14.25, 1.1, "check_predictions", "10 · stage = predictions", "gate", w=2.0)
    arrow(ax, infer["r"], gate2["l"])
    polyline_arrow(
        ax,
        [reg["b"], (14.25, 2.4), (9.3, 2.4), (9.3, 1.1), infer["l"]],
        label="the only link: the @champion alias",
        label_at=1,
        dashed=True,
    )
    ax.text(
        0.45,
        1.25,
        "A failed critical check fails its task;\nevery task after it is skipped.",
        ha="left",
        va="center",
        fontsize=9,
        color=INK,
    )
    save(fig, "jobs.png")


if __name__ == "__main__":
    architecture()
    training_recipe()
    jobs()
