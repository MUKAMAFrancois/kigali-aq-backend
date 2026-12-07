"""Figures for the notebook and the thesis. Each function returns a matplotlib Figure."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluate import AGE_LABELS, age_bucket

MODEL_ORDER = ["Persistence", "SARIMAX", "XGBoost", "SVR", "BSTS", "GPR"]
BASELINES = ["Persistence"]
COLORS = {"Persistence": "#9e9e9e", "SARIMAX": "#1565c0", "XGBoost": "#ef6c00", "SVR": "#2e7d32",
          "BSTS": "#00838f", "GPR": "#6a1b9a"}


def passes_map(passes, index, title="Road-segment passes, coloured by mean PM2.5"):
    seg = index.seg.set_index("segment_id")
    m = passes.groupby("segment_id")["pm25"].agg(["mean", "size"]).join(seg[["mid_lat", "mid_lon"]])
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(m["mid_lon"], m["mid_lat"], c=m["mean"], s=np.clip(m["size"], 5, 80), cmap="inferno_r")
    fig.colorbar(sc, ax=ax, label="mean PM2.5 (ug/m3)")
    ax.set_aspect("equal"); ax.set_title(title); ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    return fig


def diurnal(passes):
    fig, ax = plt.subplots(figsize=(9, 4))
    for c, g in passes.groupby("corridor_id"):
        ax.plot(g.groupby(g["hour_local"].astype(int))["pm25"].median(), marker="o", label=c)
    ax.set_xlabel("hour of day (local)"); ax.set_ylabel("median PM2.5 (ug/m3)")
    ax.set_title("PM2.5 through the day, by corridor"); ax.legend()
    return fig


def metric_by_horizon(metrics: pd.DataFrame, metric="RMSE", split="test"):
    t = metrics[metrics["split"] == split].pivot(index="horizon_h", columns="model", values=metric)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for m in [m for m in MODEL_ORDER if m in t]:
        ax.plot(t.index, t[m], marker="o", lw=1.2 if m in BASELINES else 2.5,
                ls="--" if m in BASELINES else "-", color=COLORS[m], label=m)
    ax.set_xticks(t.index); ax.set_xlabel("forecast horizon (h)"); ax.set_ylabel(metric)
    ax.set_title(f"{split.title()} {metric} by horizon"); ax.legend()
    return fig


def observed_vs_predicted(preds: pd.DataFrame, chosen: dict, split="test"):
    hs = sorted(chosen)
    fig, axes = plt.subplots(1, len(hs), figsize=(4.2 * len(hs), 4.2), squeeze=False)
    for ax, h in zip(axes[0], hs):
        d = preds[(preds["split"] == split) & (preds["horizon_h"] == h) & (preds["model"] == chosen[h])]
        lim = np.nanpercentile(d[["y", "pred"]].to_numpy(), 99.5)
        ax.scatter(d["y"], d["pred"], s=4, alpha=0.3, color=COLORS[chosen[h]])
        ax.plot([0, lim], [0, lim], "k--", lw=1); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_title(f"{h} h: {chosen[h]}"); ax.set_xlabel("observed"); ax.set_ylabel("predicted")
    fig.tight_layout()
    return fig


def error_by_age(preds: pd.DataFrame, chosen: dict, split="test"):
    """RMSE of the chosen model by how old the latest reading was at the cutoff (n on each bar)."""
    d = preds[(preds["split"] == split)].copy()
    d = d[d.apply(lambda r: r["model"] == chosen[r["horizon_h"]], axis=1)]
    d["age"] = age_bucket(d["last_age_min"])
    g = d.groupby(["horizon_h", "age"], observed=False)
    rmse = g.apply(lambda x: np.sqrt(np.mean((x["pred"] - x["y"]) ** 2)) if len(x) else np.nan,
                   include_groups=False).unstack().reindex(columns=AGE_LABELS)
    n = g.size().unstack().reindex(columns=AGE_LABELS)
    fig, ax = plt.subplots(figsize=(9, 4))
    rmse.plot(kind="bar", ax=ax, rot=0)
    for cont, col in zip(ax.containers, AGE_LABELS):
        ax.bar_label(cont, labels=[f"n={int(v)}" if v > 0 else "" for v in n[col].fillna(0)], fontsize=7)
    ax.set_xlabel("forecast horizon (h)"); ax.set_ylabel("RMSE (chosen model)")
    ax.set_title("Error by age of the latest reading at forecast time")
    ax.legend(title="latest reading", bbox_to_anchor=(1.01, 1), loc="upper left")
    return fig


def truth_recovery(m: pd.DataFrame, summary: dict):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(m["true"], m["est"], s=12, alpha=0.6)
    lim = np.abs(m[["true", "est"]].to_numpy()).max() * 1.05
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=1)
    ax.set_xlabel("true segment effect (log, within corridor)"); ax.set_ylabel("estimated from data")
    ax.set_title(f"Hidden road effects recovered (r = {summary['pearson_r']:.2f})")
    return fig


def importance(imp: dict, top=15, title="XGBoost feature importance"):
    s = pd.Series(imp).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7, 5))
    s.plot(kind="barh", ax=ax, color=COLORS["XGBoost"]); ax.set_title(title)
    return fig


def aqi_confusion(report: dict, title="AQI categories, test set"):
    """Confusion matrix from evaluate.aqi_report: rows observed, columns predicted."""
    labels = report["labels"]
    short = {"Unhealthy for sensitive groups": "USG", "Very unhealthy": "Very unh."}
    names = [short.get(l, l) for l in labels]
    cm = np.asarray(report["confusion"])
    fig, ax = plt.subplots(figsize=(1.1 * len(labels) + 2, 1.1 * len(labels) + 1.5))
    ax.imshow(cm, cmap="Greens")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(labels)), names, rotation=30, ha="right"); ax.set_yticks(range(len(labels)), names)
    ax.set_xlabel("predicted"); ax.set_ylabel("observed")
    ax.set_title(f"{title}
accuracy {report['accuracy']:.2f} · macro-F1 {report['macro_F1']:.2f}")
    fig.tight_layout()
    return fig
