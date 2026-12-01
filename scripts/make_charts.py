"""Generate the LinkedIn charts: baseline MoE GPT vs Middle-Stack Looped MoE GPT.

Data: W&B history exported to docs/results/data/*.json (runs h24u2b0s = baseline, v5s3ly7f = looped)
and lm-eval results (eval runs ef6w7l5f = baseline, tubmc1b0 = looped). Requires matplotlib.

Run:  python scripts/make_charts.py      (writes PNGs to docs/results/)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results"
DATA = OUT / "data"

# ---- design tokens (validated: blue/orange adjacent CVD dE 26.6; orange <3:1 -> direct labels everywhere)
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
AXIS = "#bdbdbd"
BASE = "#257de0"     # baseline  (slot 1, blue)
LOOP = "#f47230"     # looped    (slot 2, orange)
NEUTRAL_FILL = "#f3f3f3"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "DejaVu Sans"],
    "font.size": 13,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": TEXT_2,
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})

BASE_NAME = "Baseline MoE GPT (6 layers)"
LOOP_NAME = "Looped MoE GPT (2 + 2×2 + 2)"

# ---- compute per token (forward MACs on active params; lm_head tied to the embedding)
ACTIVE_PER_BLOCK = 443_648 + 4 * 1_182_080 + 3_080   # attention + 2 shared + top-2 routed experts + router
LM_HEAD = 50_257 * 384
BASE_N = 6 * ACTIVE_PER_BLOCK + LM_HEAD
LOOP_N = 8 * ACTIVE_PER_BLOCK + LM_HEAD                # 2 prelude + 2 core x 2 loops + 2 coda


def load(run):
    d = json.load(open(DATA / f"{run}.json"))["hist"]
    rows = [r for r in d["val"] if r.get("val/loss") is not None]
    rows.sort(key=lambda r: r["_step"])
    step = np.array([r["_step"] for r in rows])
    tok = np.array([r["train/tokens_seen"] for r in rows], dtype=float)
    val = np.array([r["val/loss"] for r in rows])
    return step, tok, val, d


b_step, b_tok, b_val, b_hist = load("h24u2b0s")
l_step, l_tok, l_val, l_hist = load("v5s3ly7f")
b_flops = 6 * BASE_N * b_tok
l_flops = 6 * LOOP_N * l_tok


def title(fig, main, sub):
    fig.text(0.06, 0.955, main, fontsize=20, fontweight="bold", color=TEXT, ha="left", va="top")
    fig.text(0.06, 0.905, sub, fontsize=13, color=TEXT_2, ha="left", va="top")


def footer(fig, text):
    fig.text(0.06, 0.025, text, fontsize=10, color=TEXT_2, ha="left", va="bottom")


def end_label(ax, x, y, text, color, dy=0.0):
    ax.plot([x], [y], "o", ms=8, color=color, mec=SURFACE, mew=2, zorder=5)
    ax.annotate(text, (x, y), xytext=(10, dy), textcoords="offset points",
                fontsize=12.5, color=TEXT, va="center", fontweight="bold")


# ============================================================ 1. val loss vs compute
def chart_val_vs_compute():
    fig, ax = plt.subplots(figsize=(12, 9))
    fig.subplots_adjust(left=0.09, right=0.80, top=0.82, bottom=0.12)

    ax.plot(b_flops / 1e17, b_val, color=BASE, lw=2.2, label=BASE_NAME)
    ax.plot(l_flops / 1e17, l_val, color=LOOP, lw=2.2, label=LOOP_NAME)

    # where the looped model first matches the baseline's final val loss
    target = b_val[-1]
    i = int(np.argmax(l_val <= target))
    f0, f1, v0, v1 = l_flops[i - 1], l_flops[i], l_val[i - 1], l_val[i]
    f_match = f0 + (target - v0) * (f1 - f0) / (v1 - v0)
    frac = f_match / b_flops[-1]
    ax.axhline(target, color=AXIS, lw=1, ls=(0, (4, 4)), zorder=0)
    ax.plot([f_match / 1e17], [target], "o", ms=8, color=LOOP, mec=SURFACE, mew=2, zorder=6)
    ax.annotate(f"Looped reaches the baseline's final loss\nwith {frac:.0%} of its compute",
                (f_match / 1e17, target), xytext=(-20, -70), textcoords="offset points",
                fontsize=12, color=TEXT, ha="center",
                arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=1))

    end_label(ax, b_flops[-1] / 1e17, b_val[-1], f"Baseline\n{b_val[-1]:.3f}", BASE, dy=14)
    end_label(ax, l_flops[-1] / 1e17, l_val[-1], f"Looped\n{l_val[-1]:.3f}", LOOP, dy=-6)

    ax.set_ylim(3.45, 4.6)
    ax.set_xlim(0, b_flops[-1] / 1e17 * 1.02)
    ax.set_xlabel("Training compute (×10¹⁷ FLOPs, ≈ 6·N_active·tokens)")
    ax.set_ylabel("Validation loss")
    ax.legend(loc="upper right", frameon=False, fontsize=12, bbox_to_anchor=(1.0, 1.0))

    title(fig, "Looping the middle layers: lower loss with less compute",
          "Same 93M stored parameters, same data (FineWeb-Edu, 1.8B tokens). The looped model gets ~10% less compute.")
    footer(fig, "Validation loss every 1k steps. Compute counts active MoE params incl. LM head; attention scores ignored.")
    fig.savefig(OUT / "val_loss_vs_compute.png", dpi=150)
    plt.close(fig)
    return frac


# ============================================================ 2. benchmarks
BENCH = [
    # name, metric, baseline (val, stderr), looped (val, stderr)
    ("HellaSwag", "acc_norm", (0.27415, 0.00445), (0.28938, 0.00453)),
    ("LAMBADA", "acc", (0.12478, 0.00460), (0.15195, 0.00500)),
    ("ARC-Easy", "acc", (0.46380, 0.01023), (0.47054, 0.01024)),
]


def chart_benchmarks():
    fig, ax = plt.subplots(figsize=(12, 9))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.12)
    ax.grid(axis="x", visible=False)

    x = np.arange(len(BENCH))
    w = 0.34
    gap = 0.02
    for j, (name, metric, b, l) in enumerate(BENCH):
        for off, (v, se), color in ((-w / 2 - gap / 2, b, BASE), (w / 2 + gap / 2, l, LOOP)):
            ax.bar(x[j] + off, v * 100, width=w, color=color, zorder=3)
            ax.errorbar(x[j] + off, v * 100, yerr=se * 100, color=TEXT_2, lw=1.2, capsize=4, zorder=4)
            ax.text(x[j] + off, v * 100 + se * 100 + 0.8, f"{v*100:.1f}%", ha="center", va="bottom",
                    fontsize=12.5, color=TEXT, fontweight="bold")
        delta = (l[0] - b[0]) * 100
        ax.text(x[j], max(b[0] + b[1], l[0] + l[1]) * 100 + 4.2, f"+{delta:.1f} pt", ha="center", fontsize=14,
                color=TEXT, fontweight="bold")

    ax.set_xticks(x, [f"{n}\n({m}, 0-shot)" for n, m, *_ in BENCH], fontsize=13, color=TEXT)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 60)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BASE, label=BASE_NAME), Patch(color=LOOP, label=LOOP_NAME)],
              loc="upper left", frameon=False, fontsize=12)

    title(fig, "Downstream benchmarks: looped scores higher on all three",
          "lm-evaluation-harness, zero-shot, ±1 standard error. Clear gains on LAMBADA and HellaSwag; ARC-Easy is within noise.")
    footer(fig, "LAMBADA perplexity: 2243 → 1144. Single training seed per model.")
    fig.savefig(OUT / "benchmarks.png", dpi=150)
    plt.close(fig)


# ============================================================ 3. loop dynamics
def smooth(y, k=20):
    y = np.asarray(y, dtype=float)
    if len(y) < k:
        return y
    kern = np.ones(k) / k
    pad = np.concatenate([np.full(k - 1, y[0]), y])
    return np.convolve(pad, kern, mode="valid")


def chart_loop_dynamics():
    gate = sorted(l_hist["gate"], key=lambda r: r["_step"])
    div = sorted(l_hist["div"], key=lambda r: r["_step"])
    gs = np.array([r["_step"] for r in gate]) / 1000
    gv = smooth([r["loop/gate_mean"] for r in gate])
    ds = np.array([r["_step"] for r in div]) / 1000
    dv = smooth([r["loop/routing_divergence_avg"] for r in div])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 7.5), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.14, wspace=0.22)

    a1.axhline(0.5, color=AXIS, lw=1, ls=(0, (4, 4)))
    a1.text(gs[-1], 0.515, "init 0.5", ha="right", fontsize=11, color=TEXT_2)
    a1.plot(gs, gv, color=LOOP, lw=2.2)
    end_label(a1, gs[-1], gv[-1], f"{gv[-1]:.2f}", LOOP)
    a1.set_ylim(0, 0.6)
    a1.set_title("Re-injection gate  g", loc="left", fontsize=15, fontweight="bold", pad=28)
    a1.text(0, 1.03, "Share of the token embedding mixed back in at each loop", transform=a1.transAxes,
            fontsize=11.5, color=TEXT_2)
    a1.set_xlabel("Training step (k)")

    a2.axhline(0.75, color=AXIS, lw=1, ls=(0, (4, 4)))
    a2.text(ds[-1], 0.765, "random routing ≈ 0.75", ha="right", fontsize=11, color=TEXT_2)
    a2.plot(ds, dv, color=LOOP, lw=2.2)
    end_label(a2, ds[-1], dv[-1], f"{dv[-1]:.2f}", LOOP)
    a2.set_ylim(0, 0.85)
    a2.set_title("MoE routing divergence between loops", loc="left", fontsize=15, fontweight="bold", pad=28)
    a2.text(0, 1.03, "Fraction of top-2 expert choices that change from loop 1 to loop 2",
            transform=a2.transAxes, fontsize=11.5, color=TEXT_2)
    a2.set_xlabel("Training step (k)")
    for a in (a1, a2):
        a.set_xlim(0, max(gs[-1], ds[-1]) * 1.08)

    title(fig, "What the loop learns",
          "The model leans on its own state (g → 0.17) and re-uses mostly the same experts across loops (~28% switch).")
    footer(fig, "Looped run, 50-step logs smoothed over 1k steps. Weights are shared across loops; only the router's choices can differ.")
    fig.savefig(OUT / "loop_dynamics.png", dpi=150)
    plt.close(fig)


# ============================================================ 4. architecture
def box(ax, x, y, w, h, text, fc, ec, tc=TEXT, fs=12.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color=TEXT_2, style="-|>", rad=0.0, lw=1.5):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=14,
                                 color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"))


def chart_architecture():
    fig, ax = plt.subplots(figsize=(14, 9.5))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.04)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")

    bw, bh = 3.2, 0.62
    # --- baseline column
    bx = 1.0
    ax.text(bx + bw / 2, 9.55, "Baseline", ha="center", fontsize=16, fontweight="bold", color=TEXT)
    ax.text(bx + bw / 2, 9.15, "6 blocks, each run once", ha="center", fontsize=12, color=TEXT_2)
    ys = [8.0 - i * 0.95 for i in range(8)]
    box(ax, bx, ys[0], bw, bh, "Token embedding", NEUTRAL_FILL, AXIS)
    for i in range(6):
        box(ax, bx, ys[i + 1] - 0.0, bw, bh, f"Block {i+1}  (Attn + MoE)", "#e3eefb", BASE)
    for i in range(6):
        arrow(ax, bx + bw / 2, ys[i], bx + bw / 2, ys[i + 1] + bh)
    box(ax, bx, ys[7] - 0.35, bw, bh, "LM head", NEUTRAL_FILL, AXIS)
    arrow(ax, bx + bw / 2, ys[6], bx + bw / 2, ys[7] - 0.35 + bh)
    ax.text(bx + bw / 2, 0.55, "6 effective layers", ha="center", fontsize=13, color=TEXT, fontweight="bold")

    # --- looped column
    lx = 6.3
    ax.text(lx + bw / 2, 9.55, "Middle-Stack Looped", ha="center", fontsize=16, fontweight="bold", color=TEXT)
    ax.text(lx + bw / 2, 9.15, "the same 6 blocks, middle 2 run twice", ha="center", fontsize=12, color=TEXT_2)
    box(ax, lx, ys[0], bw, bh, "Token embedding  e", NEUTRAL_FILL, AXIS)
    box(ax, lx, ys[1], bw, bh, "Prelude · Block 1", "#e3eefb", BASE)
    box(ax, lx, ys[2], bw, bh, "Prelude · Block 2", "#e3eefb", BASE)
    # core region
    core_top = ys[3] + bh + 0.25
    core_bot = ys[5] - 0.16
    ax.add_patch(FancyBboxPatch((lx - 0.25, core_bot), bw + 0.5, core_top - core_bot,
                                boxstyle="round,pad=0,rounding_size=0.2", fc="#fff1ea", ec=LOOP, lw=1.6,
                                ls=(0, (5, 3))))
    box(ax, lx, ys[3], bw, bh, "Re-injection gate", "#ffffff", LOOP, fs=12)
    box(ax, lx, ys[4], bw, bh, "Core · Block 3", "#fde3d6", LOOP)
    box(ax, lx, ys[5], bw, bh, "Core · Block 4", "#fde3d6", LOOP)
    ax.text(lx + bw + 0.4, (core_top + core_bot) / 2 + 0.05, "× 2\nloops", fontsize=15, fontweight="bold",
            color=TEXT, va="center")
    box(ax, lx, ys[6], bw, bh, "Coda · Block 5", "#e3eefb", BASE)
    box(ax, lx, ys[7], bw, bh, "Coda · Block 6", "#e3eefb", BASE)
    cx = lx + bw / 2
    arrow(ax, cx, ys[0], cx, ys[1] + bh)
    arrow(ax, cx, ys[1], cx, ys[2] + bh)
    arrow(ax, cx, ys[2], cx, ys[3] + bh)
    arrow(ax, cx, ys[3], cx, ys[4] + bh)
    arrow(ax, cx, ys[4], cx, ys[5] + bh)
    arrow(ax, cx, ys[5], cx, ys[6] + bh)
    arrow(ax, cx, ys[6], cx, ys[7] + bh)
    # loop-back arrow (core output -> gate)
    arrow(ax, lx - 0.05, ys[5] + bh / 2, lx - 0.05, ys[3] + bh / 2, color=LOOP, rad=-0.9, lw=2)
    # embedding skip into the gate
    ax.add_patch(FancyArrowPatch((lx + bw, ys[0] + bh / 2), (lx + bw, ys[3] + bh / 2), arrowstyle="-|>",
                                 mutation_scale=14, color=TEXT_2, lw=1.2, ls=(0, (3, 3)),
                                 connectionstyle="arc3,rad=-0.35"))
    ax.text(cx, 0.55, "8 effective layers · same 93M parameters", ha="center", fontsize=13,
            color=TEXT, fontweight="bold")
    ax.text(cx, 0.15, "LM head after Block 6", ha="center", fontsize=11, color=TEXT_2)

    # --- annotations column
    nx = 11.1
    notes = [
        ("Middle-stack looping", "Only the middle of the network is\nrepeated: early/late layers stay\nspecialised for input and output."),
        ("Normalized re-injection", "Each loop restarts from\ng·RMSNorm(e) + (1−g)·RMSNorm(h),\nwith a learned per-dimension gate g."),
        ("Shared KV memory (LPT)", "Loop 2 attends to loop 1's keys/values\n+ its own 32-token local window:\nno second full KV cache."),
        ("MoE inside the loop", "Same experts, but the router can\npick different ones on each pass."),
    ]
    y = 8.55
    for head, body in notes:
        ax.text(nx, y, head, fontsize=13, fontweight="bold", color=TEXT, va="top")
        ax.text(nx, y - 0.38, body, fontsize=11, color=TEXT_2, va="top", linespacing=1.35)
        y -= 2.05

    title(fig, "From a 6-layer MoE GPT to a Middle-Stack Looped Transformer",
          "No new parameters: the middle blocks are re-used, so the model gets more depth from the same weights.")
    fig.savefig(OUT / "architecture.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    chart_architecture()
    frac = chart_val_vs_compute()
    chart_benchmarks()
    chart_loop_dynamics()
    b_at = np.interp(l_flops[-1], b_flops, b_val)
    print(f"looped matches baseline final loss at {frac:.1%} of baseline compute")
    print(f"total compute: baseline {b_flops[-1]:.3e}  looped {l_flops[-1]:.3e}  ratio {l_flops[-1]/b_flops[-1]:.3f}")
    print(f"baseline val at looped's final compute: {b_at:.3f}  vs looped {l_val[-1]:.3f}")
    print(f"tokens: baseline {b_tok[-1]/1e9:.2f}B  looped {l_tok[-1]/1e9:.2f}B")
