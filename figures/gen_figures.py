"""Generate paper figures (100-round data, academic style)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
MED     = os.path.join(RESULTS, "medium")
OUT     = os.path.dirname(__file__)

# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         9,
    "axes.titlesize":    9.5,
    "axes.labelsize":    9,
    "xtick.labelsize":   8.5,
    "ytick.labelsize":   8.5,
    "legend.fontsize":   8,
    "legend.framealpha": 0.85,
    "legend.edgecolor":  "#cccccc",
    "axes.linewidth":    0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "figure.dpi":        300,
    "pdf.fonttype":      42,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# FINER-style palette — orange accent (#F39C12), muted grays, green/red deltas
# Matches the table.txt reference: \ourrow=#FFF3E0, \baserow=gray{0.96}, gain=#007A4B
P = {
    "ours":     "#F39C12",   # orange — our method accent
    "our_fill": "#FFF3E0",   # pale orange fill
    "base":     "#4A4A4A",   # dark gray — FedAvg reference
    "base_fill":"#E8E8E8",   # light gray fill for baselines
    "other":    "#888888",   # medium gray — Ditto, FedBABU
    "gain":     "#007A4B",   # green — comm saving
    "cost":     "#C82D2D",   # red   — comm extra
}

def load(path):
    with open(path) as f:
        return json.load(f)

# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: Communication comparison — direct-label conference style
# ─────────────────────────────────────────────────────────────────────────────

m_vals = {
    "PFed-AD (ours)": load(f"{MED}/pfedad_msl_alpha0.1_seed42.json")["comm_mb"],
    "FedBABU":        load(f"{MED}/fedbabu_msl_alpha0.1_seed42.json")["comm_mb"],
    "Ditto":          load(f"{MED}/ditto_msl_alpha0.1_seed42.json")["comm_mb"],
    "FedAvg":         load(f"{MED}/fedavg_msl_alpha0.1_seed42.json")["comm_mb"],
}

fedavg_comm = m_vals["FedAvg"]
names = list(m_vals.keys())
vals_gb = [v / 1000 for v in m_vals.values()]
ypos = np.arange(len(names))

# A single accent color highlights our method; direct labels make a legend
# unnecessary and remain readable when the figure is reduced in the paper.
fills = ["#E69F00", "#C9CDD1", "#9CA3AA", "#4B5563"]

fig, ax = plt.subplots(figsize=(5.2, 2.45))
bars = ax.barh(
    ypos, vals_gb, height=0.58, color=fills, edgecolor="white",
    linewidth=0.7, zorder=3
)

for i, (name, val_mb, val_gb, bar) in enumerate(
        zip(names, m_vals.values(), vals_gb, bars)):
    reduction = 100 * (1 - val_mb / fedavg_comm)
    if name == "FedAvg":
        label = f"{val_gb:.2f} GB"
    elif abs(reduction) < 0.5:
        label = f"{val_gb:.2f} GB"
    else:
        label = f"{val_gb:.2f} GB  ·  {reduction:.0f}% less"

    # Long bars carry white labels inside; short bars use outside labels.
    if val_gb > 12:
        x, ha, color = val_gb - 0.35, "right", "white"
    else:
        x, ha, color = val_gb + 0.28, "left", "#30343B"

    ax.text(
        x, bar.get_y() + bar.get_height() / 2, label,
        va="center", ha=ha, fontsize=8.6, color=color,
        fontweight="bold" if name == "PFed-AD (ours)" else "normal",
        zorder=4
    )

ax.set_yticks(ypos)
ax.set_yticklabels(names)
ax.get_yticklabels()[0].set_fontweight("bold")
ax.get_yticklabels()[0].set_color("#B66D00")
ax.invert_yaxis()
ax.set_xlabel("Total communication over 100 rounds (GB)")
ax.set_xlim(0, 22.2)
ax.set_xticks([0, 5, 10, 15, 20])
ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%d"))
ax.xaxis.grid(True, color="#E5E7EB", linewidth=0.65, zorder=0)
ax.yaxis.grid(False)
ax.tick_params(axis="y", length=0, pad=7)
ax.tick_params(axis="x", colors="#4B5563")
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color("#9CA3AF")
ax.spines["bottom"].set_linewidth(0.7)

plt.tight_layout(pad=0.35)
for ext in ("pdf", "png"):
    plt.savefig(f"{OUT}/fig2_comm_comparison.{ext}", bbox_inches="tight")
plt.close()
print("Fig 2 saved.")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: α-sweep — 100-round data, two panels
# ─────────────────────────────────────────────────────────────────────────────

alphas = [0.1, 0.5, 1.0]

def med(method, a):
    fname = f"{MED}/{method}_msl_alpha{a}_seed42.json"
    if os.path.exists(fname):
        return load(fname)
    return None

fa_comm, pf_comm = [], []
fa_f1,   pf_f1   = [], []
pf_alpha_bar     = []

for a in alphas:
    fa = med("fedavg", a);  pf = med("pfedad", a)
    fa_comm.append(fa["comm_mb"] if fa else None)
    pf_comm.append(pf["comm_mb"] if pf else None)
    fa_f1.append(fa["best_f1"] if fa else None)
    pf_f1.append(pf["best_f1"] if pf else None)
    pf_alpha_bar.append(
        pf["training_log"][-1]["avg_alpha"] if pf else None)

fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.4))

# (a) Comm vs α — FINER style: gray dashed FedAvg, orange PFed-AD, green savings
ax = axes[0]
ax.plot(alphas, fa_comm, "--",  color=P["base"],  label="FedAvg",
        lw=2.0, zorder=3, alpha=0.75)
ax.plot(alphas, pf_comm, "-o", color=P["ours"],  label="PFed-AD (ours)",
        lw=2.0, ms=6, zorder=4, markerfacecolor="white", markeredgewidth=2.0)

for a, fa, pf in zip(alphas, fa_comm, pf_comm):
    ax.plot([a, a], [pf, fa], color="#dddddd", lw=0.8, zorder=1)

for a, fa, pf in zip(alphas, fa_comm, pf_comm):
    pct = (pf - fa) / fa * 100
    ax.text(a, pf - 1000, f"−{abs(pct):.1f}%",
            fontsize=7.5, color=P["gain"], va="top", ha="center",
            fontweight="bold")

ax.set_xlabel("Dirichlet α  (more IID →)")
ax.set_ylabel("Total Comm. (MB)")
ax.set_title("(a) Communication vs. α")
ax.set_xticks(alphas)
ax.legend(loc="right", frameon=True)
ax.set_ylim(0, 24000)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
ax.yaxis.grid(True, linestyle="--", alpha=0.35, lw=0.5)
ax.set_axisbelow(True)

# (b) avg_alpha vs α — FINER orange for PFed-AD
ax = axes[1]
ax.plot(alphas, pf_alpha_bar, "D-", color=P["ours"],
        lw=2.0, ms=7, label="avg ᾱ (PFed-AD)", zorder=4,
        markerfacecolor="white", markeredgewidth=2.0)
ax.set_xlabel("Dirichlet α  (more IID →)")
ax.set_ylabel("Gradient Alignment ḿ")
ax.set_title("(b) Gradient Alignment vs. α")
ax.set_xticks(alphas)
ax.legend(loc="lower right", frameon=True)
ax.set_ylim(0.60, 0.70)
ax.yaxis.grid(True, linestyle="--", alpha=0.35, lw=0.5)
ax.set_axisbelow(True)

for a, val in zip(alphas, pf_alpha_bar):
    ax.annotate(f"{val:.3f}", xy=(a, val),
                xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=8, color=P["ours"], fontweight="bold")

plt.tight_layout(pad=0.6)
for ext in ("pdf", "png"):
    plt.savefig(f"{OUT}/fig3_alpha_sweep.{ext}", bbox_inches="tight")
plt.close()
print("Fig 3 saved.")

print("All figures generated successfully.")
