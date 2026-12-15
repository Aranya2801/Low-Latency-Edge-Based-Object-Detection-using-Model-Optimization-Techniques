"""Build the figures and the markdown tables in report/ from results/.

    python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from edgedet.data import VOC_CLASSES  # noqa: E402

RES = Path("results")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def load_eval():
    rows = []
    for p in sorted((RES / "eval").rglob("*.json")):
        r = json.loads(p.read_text())
        rows.append({"name": r["name"], "onnx": r["onnx"], "mAP50": r["mAP50"],
                     "mAP50_95": r["mAP50_95"], "size_mb": r["size_mb"],
                     "ap50": r["ap50_per_class"]})
    return pd.DataFrame(rows)


def load_latency():
    df = pd.read_csv(RES / "latency.csv")
    return df.rename(columns={"name": "onnx"})


def merged():
    ev = load_eval()
    lat = load_latency()
    wide = lat.pivot_table(index="onnx", columns="threads", values="median_ms")
    wide.columns = [f"lat_t{c}" for c in wide.columns]
    e2e = lat.pivot_table(index="onnx", columns="threads", values="e2e_median_ms")
    e2e.columns = [f"e2e_t{c}" for c in e2e.columns]
    return ev.merge(wide, left_on="onnx", right_index=True, how="left").merge(
        e2e, left_on="onnx", right_index=True, how="left")


def fig_pareto(df):
    # The pruned model (mAP50-95 0.26) is left out: it would stretch the y-axis so far
    # that the differences between everything else disappear. It is in the report table.
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    groups = [
        ("FP32", BLUE, "o", "_fp32", (6, -10)),
        ("INT8", ORANGE, "s", "_int8", (-6, 6)),
    ]
    for label, color, marker, suffix, offset in groups:
        g = df[df.name.str.startswith("res/") & df.name.str.endswith(suffix)].dropna(subset=["lat_t1"])
        for model in ("yolov8n", "yolov8s"):
            sub = g[g.name.str.contains(f"/{model}_")].sort_values("lat_t1")
            ax.plot(sub.lat_t1, sub.mAP50_95, color=color, lw=1.2, alpha=0.6, zorder=1)
        ax.scatter(g.lat_t1, g.mAP50_95, s=44, color=color, marker=marker, label=label,
                   edgecolor="white", linewidth=1.5, zorder=3)
        for _, r in g.iterrows():
            model, size = r["name"].split("/")[-1].split("_")[:2]
            off = (6, -10) if (model, size, suffix) == ("yolov8s", "640", "_int8") else offset
            ax.annotate(f"{model.replace('yolov8', 'v8')} {size}", (r.lat_t1, r.mAP50_95),
                        xytext=off, textcoords="offset points", fontsize=7, color=TEXT2,
                        ha="left" if off[0] > 0 else "right")
    ax.set_xscale("log")
    ax.set_xlim(8, 350)
    ax.set_xticks([10, 20, 50, 100, 200])
    ax.set_xticklabels(["10", "20", "50", "100", "200"])
    ax.set_xlabel("Latency, 1 thread, median (ms, log scale)")
    ax.set_ylabel("mAP50-95, VOC2007 test")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.savefig(FIG / "pareto_latency_vs_map.png")
    plt.close(fig)


def fig_quant(df):
    q = df[df.name.str.startswith("quant/")].copy()
    q["variant"] = q.name.str.replace("quant/yolov8n_640_", "", regex=False)
    q = q[~q.variant.str.contains("calib")]
    order = q.sort_values("mAP50_95").variant.tolist()
    q = q.set_index("variant").loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8), sharey=True)
    axes[0].barh(order, q.mAP50_95, color=BLUE, height=0.6)
    axes[0].set_xlabel("mAP50-95")
    axes[0].set_xlim(0, max(q.mAP50_95) * 1.12)
    for i, v in enumerate(q.mAP50_95):
        axes[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7, color=TEXT)
    axes[1].barh(order, q.lat_t1, color=BLUE, height=0.6)
    axes[1].set_xlabel("Latency, 1 thread, median (ms)")
    for i, v in enumerate(q.lat_t1):
        if pd.notna(v):
            axes[1].text(v + 1, i, f"{v:.1f}", va="center", fontsize=7, color=TEXT)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "quant_ablation.png")
    plt.close(fig)


def fig_distill():
    files = sorted((RES / "distill").glob("*_history.csv"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for f, color in zip(files, (BLUE, ORANGE, AQUA)):
        h = pd.read_csv(f)
        smooth = h.loss.rolling(25, min_periods=1).mean()
        ratio = f.stem.split("_p")[1].split("_")[0]
        ax.plot(h.step, smooth, color=color, lw=2, label=f"{int(ratio)}% channels pruned")
    ax.set_xlabel("step (batch of 8)")
    ax.set_ylabel("distillation loss (25-step mean)")
    ax.legend(frameon=False)
    fig.savefig(FIG / "distillation_loss.png")
    plt.close(fig)


def fig_per_class(df, base="res/yolov8n_640_fp32", other=None):
    if other is None or other not in set(df.name):
        return
    a = df.set_index("name").loc[base, "ap50"]
    b = df.set_index("name").loc[other, "ap50"]
    d = pd.Series([y - x for x, y in zip(a, b)], index=VOC_CLASSES).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(d.index, d.values * 100, color=BLUE, height=0.6)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("AP50 change, INT8 vs FP32 (points)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "per_class_ap_change.png")
    plt.close(fig)


def md_table(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt[c](r[c]) if c in fmt else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    df = merged()
    df.drop(columns=["ap50"]).to_csv(RES / "summary.csv", index=False, float_format="%.4f")
    fig_pareto(df)
    fig_quant(df)
    fig_distill()
    fig_per_class(df, other="res/yolov8n_640_int8")
    print(df.drop(columns=["ap50", "onnx"]).to_string())


if __name__ == "__main__":
    main()
