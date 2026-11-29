"""HW2 results tables (Markdown) from the nanolm run directories, plus quick-look figures.

usage: python scripts/results_tables.py outputs/nanolm/sweeps results   (writes results.md + quick-look PNGs)
"""
import json, re, sys, math
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/nanolm/sweeps")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "hw2_out")
OUT.mkdir(parents=True, exist_ok=True)
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2})
md = []


def load(sweep):
    runs = {}
    for d in sorted((ROOT / sweep).glob("*_s*")):
        if not (d / "metrics.json").exists():
            continue
        m = json.loads((d / "metrics.json").read_text())
        ev = [json.loads(l) for l in (d / "eval_log.jsonl").read_text().splitlines() if l.strip()]
        out = (d / "stdout.log").read_text() if (d / "stdout.log").exists() else ""
        p = re.search(r"\(([\d.]+) passes over train\)", out)
        m["passes"] = float(p.group(1)) if p else float("nan")
        v = re.search(r"vocab[= ]([\d,]+)", out)
        m["vocab"] = int(v.group(1).replace(",", "")) if v else None
        m["curve"] = ev
        runs.setdefault(m["name"], {})[m["seed"]] = m
    return runs


def paired(runs, a, b):
    """b - a, paired by seed. Returns (per-seed diffs, mean, p)."""
    seeds = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
    d = np.array([runs[b][s]["val_bpb"] - runs[a][s]["val_bpb"] for s in seeds])
    p = stats.ttest_rel([runs[b][s]["val_bpb"] for s in seeds], [runs[a][s]["val_bpb"] for s in seeds]).pvalue if len(d) > 1 else float("nan")
    return seeds, d, (d.mean() if len(d) else float("nan")), p


def ms(runs, n):
    v = np.array([r["val_bpb"] for r in runs[n].values()])
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else float("nan")), len(v)


# ------------------------------------------------------------------ Part 2: recipe
R = load("hw2_recipe")
if R:
    order = [n for n in ["gpt2_textbook", "textbook_plus_rope", "plus_rmsnorm_rope", "plus_wsd_adamw", "plus_muon", "muon_cosine"] if n in R]
    label = {"gpt2_textbook": "Textbook GPT (LN, learned pos, bias, AdamW+cosine)",
             "textbook_plus_rope": "Diagnostic: textbook + RoPE only",
             "plus_rmsnorm_rope": "+ RMSNorm/RoPE, no bias",
             "plus_wsd_adamw": "+ WSD schedule (AdamW)",
             "plus_muon": "+ Muon (WSD)",
             "muon_cosine": "Control: Muon + cosine"}
    md += ["## Part 2: training recipe (4x256 GPT, 16.4M FineWeb tokens, 2 seeds)", "",
           "| config | val bpb (mean ± sd) | seeds | params | train min/run |", "|---|---:|---:|---:|---:|"]
    for n in order:
        m, s, k = ms(R, n)
        r0 = next(iter(R[n].values()))
        tmin = np.mean([r["train_time_sec"] for r in R[n].values()]) / 60
        md.append(f"| {label[n]} | {m:.4f} ± {s:.4f} | {k} | {r0['params']/1e6:.2f}M | {tmin:.1f} |")
    md += ["", "Paired differences (B − A, same seeds; negative = B is better). p = paired t-test, df = n_seeds − 1.", "",
           "| comparison | A | B | per-seed diffs | mean diff | paired p |", "|---|---|---|---|---:|---:|"]
    comps = [("chain: + RMSNorm/RoPE", "gpt2_textbook", "plus_rmsnorm_rope"),
             ("chain: + WSD", "plus_rmsnorm_rope", "plus_wsd_adamw"),
             ("chain: + Muon", "plus_wsd_adamw", "plus_muon"),
             ("total", "gpt2_textbook", "plus_muon"),
             ("schedule effect under AdamW", "plus_rmsnorm_rope", "plus_wsd_adamw"),
             ("schedule effect under Muon", "muon_cosine", "plus_muon"),
             ("optimizer effect under cosine", "plus_rmsnorm_rope", "muon_cosine"),
             ("optimizer effect under WSD", "plus_wsd_adamw", "plus_muon"),
             ("diagnostic: RoPE alone (LN+bias kept)", "gpt2_textbook", "textbook_plus_rope"),
             ("diagnostic: then RMSNorm + no bias", "textbook_plus_rope", "plus_rmsnorm_rope")]
    for t, a, b in comps:
        if a in R and b in R:
            seeds, d, mean, p = paired(R, a, b)
            if len(d):
                md.append(f"| {t} | {a} | {b} | {', '.join(f'{x:+.4f}' for x in d)} | **{mean:+.4f}** | {p:.3g} |")
    noise = np.nanmedian([ms(R, n)[1] for n in order])
    md += ["", f"Seed noise floor (median within-config sd): {noise:.4f} bpb.", ""]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, n in enumerate(order):
        cs = list(R[n].values())
        x = np.array([e["train_tokens"] for e in cs[0]["curve"]]) / 1e6
        Y = np.array([[e["bpb"] for e in c["curve"]] for c in cs])
        ls = "--" if n in ("muon_cosine", "textbook_plus_rope") else "-"
        ax.plot(x, Y.mean(0), ls, color=PAL[i], marker="o", ms=4, label=label[n])
        ax.fill_between(x, Y.min(0), Y.max(0), color=PAL[i], alpha=0.15, lw=0)
    ax.set_xlabel("training tokens (millions)"); ax.set_ylabel("validation bits per byte (bpb)")
    ax.set_title("Recipe study: validation bpb vs. tokens (mean of 2 seeds, band = seed range)", fontsize=10)
    ax.legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(OUT / "fig2_recipe_curves.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ys = np.arange(len(order))[::-1]
    for i, n in enumerate(order):
        vals = [r["val_bpb"] for r in R[n].values()]
        ax.barh(ys[i], np.mean(vals), color=PAL[i], height=0.6)
        ax.scatter(vals, [ys[i]] * len(vals), color="#222", s=14, zorder=3)
        ax.text(np.mean(vals) + 0.01, ys[i], f"{np.mean(vals):.3f}", va="center", fontsize=8)
    ax.set_yticks(ys); ax.set_yticklabels([label[n] for n in order], fontsize=8)
    lo = min(r["val_bpb"] for n in order for r in R[n].values())
    ax.set_xlim(lo - 0.1, max(r["val_bpb"] for n in order for r in R[n].values()) + 0.08)
    ax.set_xlabel("final validation bpb (bar = mean, dots = seeds; lower is better)")
    fig.tight_layout(); fig.savefig(OUT / "fig2_recipe_bars.png", dpi=160); plt.close(fig)

# ------------------------------------------------------------------ Part 3: scaling
S = load("hw2_scaling")
if S:
    rows = sorted(((r["params_non_embedding"], n, r) for n, d in S.items() for r in d.values()))
    md += ["## Part 3: scaling at a fixed budget (8.19M tokens; RMSNorm+RoPE+SwiGLU, Muon+WSD; 1 seed)", "",
           "| model | non-emb params | total params | train FLOPs (6·N·D, N = non-emb) | val bpb | train min |",
           "|---|---:|---:|---:|---:|---:|"]
    for N, n, r in rows:
        F = 6 * N * r["tokens_seen"]
        md.append(f"| {n} | {N/1e6:.3f}M | {r['params']/1e6:.3f}M | {F:.2e} | {r['val_bpb']:.4f} | {r['train_time_sec']/60:.1f} |")
    Ns = np.array([x[0] for x in rows]); B = np.array([x[2]["val_bpb"] for x in rows])
    D = rows[0][2]["tokens_seen"]
    if len(rows) >= 3:
        sl = np.polyfit(np.log10(Ns), B, 1)[0]
        steps = [f"{rows[i][1]}→{rows[i+1][1]}: {B[i+1]-B[i]:+.4f} bpb for ×{Ns[i+1]/Ns[i]:.2f} params = {(B[i+1]-B[i])/math.log2(Ns[i+1]/Ns[i]):+.4f} per doubling" for i in range(len(rows) - 1)]
        md += ["", f"Log-linear fit: {sl:+.3f} bpb per 10× non-embedding parameters.", "", "Step-by-step: " + "; ".join(steps) + ".", ""]
    for xkey, xl, fn in [("N", "non-embedding parameters", "fig3_scaling_params.png"),
                         ("F", "training FLOPs (6 · N_non-emb · D)", "fig3_scaling_flops.png")]:
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        x = Ns if xkey == "N" else 6 * Ns * D
        ax.plot(x, B, "-o", color=PAL[0], ms=7)
        for xi, bi, (_, n, _) in zip(x, B, rows):
            ax.annotate(n, (xi, bi), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlabel(xl + " (log scale)"); ax.set_ylabel("validation bpb")
        ax.set_title(f"Fixed budget D = {D/1e6:.2f}M tokens", fontsize=10)
        fig.tight_layout(); fig.savefig(OUT / fn, dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (N, n, r) in enumerate(rows):
        ax.plot([e["train_tokens"] / 1e6 for e in r["curve"]], [e["bpb"] for e in r["curve"]], "-o", ms=4, color=PAL[i], label=f"{n} ({N/1e6:.2f}M non-emb)")
    ax.set_xlabel("training tokens (millions)"); ax.set_ylabel("validation bpb"); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig3_scaling_curves.png", dpi=160); plt.close(fig)

X = load("hw2_tokens2x")
if S and X and "d256_l4_2xtok" in X:
    x2 = next(iter(X["d256_l4_2xtok"].values()))
    base = S["d256_l4"][1337]; big = S["d320_l5"][1337]
    md += ["### 2x model or 2x tokens? (from d256_l4, seed 1337)", "",
           "| option | non-emb params | tokens | train FLOPs (6ND) | val bpb | Δ vs d256_l4 @ 8.2M |", "|---|---:|---:|---:|---:|---:|"]
    for t, r in [("baseline d256_l4", base), ("~2x model: d320_l5", big), ("2x tokens: d256_l4", x2)]:
        N = r["params_non_embedding"]; D_ = r["tokens_seen"]
        md.append(f"| {t} | {N/1e6:.3f}M | {D_/1e6:.1f}M | {6*N*D_:.2e} | {r['val_bpb']:.4f} | {r['val_bpb']-base['val_bpb']:+.4f} |")
    md.append("")
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    rs = sorted(S.items(), key=lambda kv: next(iter(kv[1].values()))["params_non_embedding"])
    F = [6 * next(iter(d.values()))["params_non_embedding"] * next(iter(d.values()))["tokens_seen"] for _, d in rs]
    ax.plot(F, [next(iter(d.values()))["val_bpb"] for _, d in rs], "-o", color=PAL[0], ms=7, label="model-size sweep, 8.2M tokens")
    ax.plot([6 * x2["params_non_embedding"] * x2["tokens_seen"]], [x2["val_bpb"]], "D", color=PAL[1], ms=9, label="d256_l4, 16.4M tokens (2x)")
    ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlabel("training FLOPs (6 · N_non-emb · D, log scale)"); ax.set_ylabel("validation bpb")
    ax.legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(OUT / "fig3_model_vs_tokens.png", dpi=160); plt.close(fig)

# ------------------------------------------------------------------ Part 1: tokenizers
T = load("hw2_tokenizers")
if T:
    md += ["## Part 1: tokenizers (4x256 modern Transformer, Tiny Shakespeare, 2000 x 8192 tokens)", "",
           "Main table uses seed 1337 (the sweep's seed). Best = lowest periodic val bpb (every 250 steps; the periodic eval covers the whole 111k-char val split).", "",
           "| run | vocab | bytes/token | passes | final val bpb | best val bpb (step) | final − best | val ppl (per token) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    order = [n for n in ["char", "byte", "word_2048", "sp_bpe_512", "sp_bpe_2048", "word_8192", "word_8192_es750", "word_8192_drop03"] if n in T]
    for n in order:
        r = T[n][1337] if 1337 in T[n] else next(iter(T[n].values()))
        best = min(r["curve"], key=lambda e: e["bpb"])
        md.append(f"| {n} | {r.get('vocab') or ''} | {r.get('val_bytes_per_token', float('nan')):.2f} | {r['passes']:.1f} | "
                  f"{r['val_bpb']:.4f} | {best['bpb']:.4f} ({best['step']}) | {r['val_bpb']-best['bpb']:+.4f} | {r.get('val_ppl', float('nan')):.1f} |")
    md.append("")
    fx = [n for n in ["word_8192", "word_8192_es750", "word_8192_drop03"] if n in T]
    if len(fx) > 1:
        md += ["### Fixing word_8192 overfitting (all seeds)", "", "| run | seeds | final val bpb (mean ± sd) | best val bpb (mean) |", "|---|---:|---:|---:|"]
        for n in fx:
            m, sd, k = ms(T, n)
            bb = np.mean([min(e["bpb"] for e in r["curve"]) for r in T[n].values()])
            md.append(f"| {n} | {k} | {m:.4f} ± {sd:.4f} | {bb:.4f} |")
        md += ["", "| comparison | per-seed diffs | mean diff | paired p |", "|---|---|---:|---:|"]
        for b in fx[1:]:
            seeds, d, mean, p = paired(T, "word_8192", b)
            md.append(f"| {b} − word_8192 | {', '.join(f'{x:+.4f}' for x in d)} | **{mean:+.4f}** | {p:.3g} |")
        if "word_8192_es750" in T and "word_8192_drop03" in T:
            seeds, d, mean, p = paired(T, "word_8192_es750", "word_8192_drop03")
            md.append(f"| word_8192_drop03 − word_8192_es750 | {', '.join(f'{x:+.4f}' for x in d)} | **{mean:+.4f}** | {p:.3g} |")
        md.append("")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, n in enumerate(order):
        r = T[n][1337] if 1337 in T[n] else next(iter(T[n].values()))
        ls = "--" if n.startswith("word_8192_") else "-"
        ax.plot([e["train_tokens"] / 1e6 for e in r["curve"]], [e["bpb"] for e in r["curve"]], ls, marker="o", ms=3, color=PAL[i % 8], label=n)
    ax.set_xlabel("training tokens (millions)"); ax.set_ylabel("validation bpb"); ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.set_title("Tokenizer study: validation bpb during training", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "fig1_tokenizer_curves.png", dpi=160); plt.close(fig)

(OUT / "results.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
