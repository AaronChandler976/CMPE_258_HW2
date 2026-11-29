"""HW2 figures, read straight from the nanolm run directories.

    python make_figures.py outputs/nanolm/sweeps figures/

Writes fig1_tokenizers.png, fig2_recipe_curves.png, fig2_recipe_summary.png, fig3_scaling.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                        "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY = "#8a8a8a"
plt.rcParams.update({
    "font.family": ["Carlito", "DejaVu Sans"], "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555", "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.7,
    "xtick.color": "#444", "ytick.color": "#444", "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 1.8, "lines.markersize": 4,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})


def load(sweep):
    runs = {}
    for d in sorted((ROOT / sweep).glob("*_s*")):
        if (d / "metrics.json").exists():
            m = json.loads((d / "metrics.json").read_text())
            m["curve"] = [json.loads(l) for l in (d / "eval_log.jsonl").read_text().splitlines() if l.strip()]
            runs.setdefault(m["name"], {})[m["seed"]] = m
    return runs


def curve(runs):
    """mean and (min, max) over seeds of periodic val bpb, x in millions of tokens."""
    cs = list(runs.values())
    x = np.array([e["train_tokens"] for e in cs[0]["curve"]]) / 1e6
    y = np.array([[e["bpb"] for e in c["curve"]] for c in cs])
    return x, y.mean(0), y.min(0), y.max(0)


# ---------------------------------------------------------------- Figure 1: tokenizers
T = load("hw2_tokenizers")
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
toks = [("char", "char (65)", BLUE), ("byte", "byte (256)", ORANGE), ("word_2048", "word, 2048", AQUA),
        ("sp_bpe_512", "BPE, 512", YELLOW), ("sp_bpe_2048", "BPE, 2048", PINK), ("word_8192", "word, 8192", VIOLET)]
for key, lab, col in toks:
    r = T[key][1337]
    x = [e["train_tokens"] / 1e6 for e in r["curve"]]
    y = [e["bpb"] for e in r["curve"]]
    a.plot(x, y, "-o", color=col, label=lab)
    i = int(np.argmin(y))
    a.plot(x[i], y[i], "o", ms=8, mfc="none", mec=col, mew=1.4)
a.set_title("(a) Six tokenizers, same model and budget (seed 1337)")
a.set_xlabel("training tokens (millions)"); a.set_ylabel("validation bits per byte")
a.legend(ncol=2, loc="upper right")
a.text(0.02, 0.03, "open circle = best checkpoint", transform=a.transAxes, fontsize=8, color="#555")
for key, lab, col, ls in [("word_8192", "word-8192 (baseline)", VIOLET, "-"),
                          ("word_8192_es750", "fix 1: 750-step schedule", GREEN, "-"),
                          ("word_8192_drop03", "fix 2: dropout 0.3", RED, "-")]:
    x, m, lo, hi = curve(T[key])
    b.plot(x, m, ls, marker="o", color=col, label=lab)
    b.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
b.set_title("(b) Fixing word-8192 overfitting (mean of 2 seeds)")
b.set_xlabel("training tokens (millions)")
b.legend(loc="upper right")
fig.tight_layout(w_pad=1.5)
fig.savefig(OUT / "fig1_tokenizers.png"); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: recipe
R = load("hw2_recipe")
rec = [("gpt2_textbook", "Textbook GPT", BLUE, "-"),
       ("plus_rmsnorm_rope", "+ RMSNorm/RoPE", ORANGE, "-"),
       ("plus_wsd_adamw", "+ WSD", AQUA, "-"),
       ("plus_muon", "+ Muon", RED, "-"),
       ("muon_cosine", "Control: Muon + cosine", VIOLET, "--"),
       ("textbook_plus_rope", "Diagnostic: textbook + RoPE only", GREY, ":")]
fig, ax = plt.subplots(figsize=(6.4, 3.7))
for key, lab, col, ls in rec:
    x, m, lo, hi = curve(R[key])
    ax.plot(x, m, ls, marker="o", color=col, label=lab)
    ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
ax.set_xlabel("training tokens (millions)"); ax.set_ylabel("validation bits per byte")
ax.set_title("Validation bpb during training (mean of 2 seeds, band = seed range)")
ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "fig2_recipe_curves.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.4, 3.7))
order = rec[::-1]
for i, (key, lab, col, _) in enumerate(order):
    v = np.array([r["val_bpb"] for r in R[key].values()])
    ax.plot([v.min(), v.max()], [i, i], color=col, lw=2.5, solid_capstyle="round")
    ax.plot(v, [i] * len(v), "o", color=col, ms=6, mec="white", mew=0.8)
    ax.plot(v.mean(), i, "|", color="#222", ms=12, mew=1.5)
    ax.text(v.max() + 0.015, i, f"{v.mean():.3f}", va="center", fontsize=9, color="#222")
ax.set_yticks(range(len(order))); ax.set_yticklabels([o[1] for o in order], fontsize=9)
ax.grid(axis="y", visible=False)
ax.set_xlim(1.78, 2.56)
ax.set_xlabel("final validation bpb (lower is better)")
ax.set_title("Final bpb: dots = seeds, tick = mean")
fig.tight_layout(); fig.savefig(OUT / "fig2_recipe_summary.png"); plt.close(fig)

# ---------------------------------------------------------------- Figure 3: scaling
S = load("hw2_scaling")
X = load("hw2_tokens2x")
rows = sorted((r["params_non_embedding"], n, r) for n, d in S.items() for r in d.values())
N = np.array([x[0] for x in rows]); B = np.array([x[2]["val_bpb"] for x in rows]); D = rows[0][2]["tokens_seen"]
lab = {"d128_l2": "128×2", "d192_l3": "192×3", "d256_l4": "256×4", "d320_l5": "320×5", "d384_l6": "384×6"}
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
for ax, x, xl in [(a, N, "non-embedding parameters (log scale)"), (b, 6 * N * D, "training FLOPs, 6·N·D (log scale)")]:
    ax.plot(x, B, "-o", color=BLUE, ms=6, label=f"model-size sweep, D = {D/1e6:.1f}M tokens")
    for xi, bi, (_, n, _) in zip(x, B, rows):
        ax.annotate(lab[n], (xi, bi), textcoords="offset points", xytext=(5, 5), fontsize=8.5, color="#333")
    ax.set_xscale("log"); ax.set_xlabel(xl)
    ax.xaxis.set_minor_formatter(mt.NullFormatter())
a.set_ylabel("validation bits per byte")
fit = np.polyfit(np.log10(N), B, 1)
xx = np.logspace(np.log10(N.min()), np.log10(N.max()), 50)
a.plot(xx, np.polyval(fit, np.log10(xx)), ":", color=GREY, lw=1.2, label=f"log-linear fit, {fit[0]:+.3f} bpb per 10×".replace("-", "−"))
a.set_title("(a) bpb vs. model size at a fixed token budget"); a.legend(loc="upper right")
x2 = X["d256_l4_2xtok"][1337]
b.plot(6 * x2["params_non_embedding"] * x2["tokens_seen"], x2["val_bpb"], "D", color=ORANGE, ms=8,
       label="256×4 trained on 2× tokens (16.4M)")
b.annotate("", xy=(6 * x2["params_non_embedding"] * x2["tokens_seen"], x2["val_bpb"] + 0.01),
           xytext=(6 * S["d256_l4"][1337]["params_non_embedding"] * D, S["d256_l4"][1337]["val_bpb"] - 0.01),
           arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))
b.set_title("(b) bpb vs. training compute"); b.legend(loc="upper right")
fig.tight_layout(w_pad=1.5); fig.savefig(OUT / "fig3_scaling.png"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
