"""Generate fig4: two-panel — F1 dynamics + convergence efficiency bar."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
MED     = os.path.join(RESULTS, "medium")
OUT     = os.path.dirname(__file__)

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         9,
    "axes.titlesize":    9,
    "axes.labelsize":    8.5,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   7.5,
    "legend.framealpha": 0.88,
    "legend.edgecolor":  "#cccccc",
    "axes.linewidth":    0.8,
    "figure.dpi":        300,
    "pdf.fonttype":      42,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

C = {
    "fedavg":  "#C0392B",
    "fedbabu": "#8E44AD",
    "pfedad":  "#2471A3",
    "scaffold":"#E67E22",
    "ditto":   "#27AE60",
}

def load(path):
    with open(path) as f:
        return json.load(f)

def get_log(fname):
    d = load(fname)
    log = d["training_log"]
    return (
        [e["round"]   for e in log],
        [e["f1"]      for e in log],
        [e["comm_mb"] for e in log],
    )

fa_r, fa_f, fa_c = get_log(f"{MED}/fedavg_msl_alpha0.1_seed42.json")
fb_r, fb_f, fb_c = get_log(f"{MED}/fedbabu_msl_alpha0.1_seed42.json")
pf_r, pf_f, pf_c = get_log(f"{MED}/pfedad_msl_alpha0.1_seed42.json")
sc_r, sc_f, sc_c = get_log(f"{MED}/scaffold_msl_alpha0.1_seed42.json")
dt_r, dt_f, dt_c = get_log(f"{MED}/ditto_msl_alpha0.1_seed42.json")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, 2.8),
                                gridspec_kw={"width_ratios": [1.55, 1]})

# ── Panel (a): F1 vs round ───────────────────────────────────────────────────
TARGET = 0.0834

ax1.plot(sc_r, sc_f, color=C["scaffold"], lw=1.2, ls=(0, (4, 2)),
         label="SCAFFOLD", zorder=2, alpha=0.9)
ax1.plot(dt_r, dt_f, color=C["ditto"],   lw=1.2, ls=(0, (2, 2)),
         label="Ditto", zorder=2, alpha=0.9)
ax1.plot(fa_r, fa_f, color=C["fedavg"],  lw=1.7,
         label="FedAvg", zorder=3)
ax1.plot(fb_r, fb_f, color=C["fedbabu"], lw=1.7,
         label="FedBABU", zorder=3)
ax1.plot(pf_r, pf_f, color=C["pfedad"],  lw=2.1,
         label="PFed-AD (ours)", zorder=4)

# POT drift zone
ax1.axvspan(70, 80, alpha=0.09, color="#e74c3c", zorder=0)
ax1.text(75, 0.0625, "Threshold\ndrift", ha="center", fontsize=6.2,
         color="#c0392b", style="italic")

# Target line
ax1.axhline(TARGET, color="#999999", lw=0.7, ls=":", alpha=0.6, zorder=1)
ax1.text(2, TARGET + 0.0005, f"F1={TARGET}", fontsize=6.5, color="#777777")

ax1.set_xlabel("Training Round")
ax1.set_ylabel("PA-F1")
ax1.set_title("(a) Training Dynamics")
ax1.set_xlim(0, 105)
ax1.set_ylim(0.061, 0.092)
ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
ax1.yaxis.grid(True, linestyle="--", alpha=0.3, lw=0.5)
ax1.set_axisbelow(True)
ax1.legend(loc="lower left", frameon=True, fontsize=7.2,
           labelspacing=0.25, handlelength=1.8)

# ── Panel (b): comm at round 10 (convergence efficiency) ────────────────────
names  = ["FedAvg", "Ditto", "FedBABU", "PFed-AD\n(ours)"]
values = [fa_c[0], dt_c[0], fb_c[0], pf_c[0]]
clrs2  = [C["fedavg"], C["ditto"], C["fedbabu"], C["pfedad"]]
yticks = list(range(len(names)))

bars = ax2.barh(yticks, values, color=clrs2, height=0.52, zorder=3)
bars[3].set_edgecolor("#1A5276")
bars[3].set_linewidth(1.3)

for bar, val in zip(bars, values):
    x_out = val + 3
    ax2.text(x_out, bar.get_y() + bar.get_height() / 2,
             f"{val:.0f}", va="center", ha="left", fontsize=7)

# Efficiency annotation: PFed-AD vs FedAvg
ratio = values[0] / values[3]
ax2.annotate(f"×{ratio:.1f}\nvs FedAvg",
             xy=(values[3] + 2, yticks[3]),
             xytext=(values[3] + 60, yticks[3] - 0.5),
             fontsize=6.5, color=C["pfedad"], ha="left", va="top",
             arrowprops=dict(arrowstyle="-|>", color=C["pfedad"],
                             lw=0.6, mutation_scale=6))

ax2.set_yticks(yticks)
ax2.set_yticklabels(names)
ax2.set_xlabel("Comm at Round 10 (MB)")
ax2.set_title("(b) Convergence Efficiency")
ax2.set_xlim(0, 310)
ax2.xaxis.grid(True, linestyle="--", alpha=0.35, lw=0.5, zorder=0)
ax2.set_axisbelow(True)

plt.tight_layout(pad=0.5, w_pad=1.0)
for ext in ("pdf", "png"):
    plt.savefig(f"{OUT}/fig4_conv_curve.{ext}", bbox_inches="tight")
plt.close()
print("Fig 4 saved.")
