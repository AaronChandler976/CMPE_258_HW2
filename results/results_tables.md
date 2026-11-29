## Part 2: training recipe (4x256 GPT, 16.4M FineWeb tokens, 2 seeds)

| config | val bpb (mean ± sd) | seeds | params | train min/run |
|---|---:|---:|---:|---:|
| Textbook GPT (LN, learned pos, bias, AdamW+cosine) | 2.4890 ± 0.0040 | 2 | 3.68M | 23.6 |
| Diagnostic: textbook + RoPE only | 2.1116 ± 0.0011 | 2 | 3.42M | 20.1 |
| + RMSNorm/RoPE, no bias | 2.1240 ± 0.0021 | 2 | 3.41M | 22.2 |
| + WSD schedule (AdamW) | 2.0672 ± 0.0003 | 2 | 3.41M | 23.4 |
| + Muon (WSD) | 1.8259 ± 0.0026 | 2 | 3.41M | 24.4 |
| Control: Muon + cosine | 1.8386 ± 0.0055 | 2 | 3.41M | 24.5 |

Paired differences (B − A, same seeds; negative = B is better). p = paired t-test, df = n_seeds − 1.

| comparison | A | B | per-seed diffs | mean diff | paired p |
|---|---|---|---|---:|---:|
| chain: + RMSNorm/RoPE | gpt2_textbook | plus_rmsnorm_rope | -0.3607, -0.3693 | **-0.3650** | 0.00753 |
| chain: + WSD | plus_rmsnorm_rope | plus_wsd_adamw | -0.0581, -0.0555 | **-0.0568** | 0.0142 |
| chain: + Muon | plus_wsd_adamw | plus_muon | -0.2434, -0.2392 | **-0.2413** | 0.00551 |
| total | gpt2_textbook | plus_muon | -0.6622, -0.6641 | **-0.6631** | 0.000924 |
| schedule effect under AdamW | plus_rmsnorm_rope | plus_wsd_adamw | -0.0581, -0.0555 | **-0.0568** | 0.0142 |
| schedule effect under Muon | muon_cosine | plus_muon | -0.0107, -0.0147 | **-0.0127** | 0.0995 |
| optimizer effect under cosine | plus_rmsnorm_rope | muon_cosine | -0.2908, -0.2801 | **-0.2854** | 0.012 |
| optimizer effect under WSD | plus_wsd_adamw | plus_muon | -0.2434, -0.2392 | **-0.2413** | 0.00551 |
| diagnostic: RoPE alone (LN+bias kept) | gpt2_textbook | textbook_plus_rope | -0.3738, -0.3810 | **-0.3774** | 0.0061 |
| diagnostic: then RMSNorm + no bias | textbook_plus_rope | plus_rmsnorm_rope | +0.0131, +0.0117 | **+0.0124** | 0.036 |

Seed noise floor (median within-config sd): 0.0024 bpb.

## Part 3: scaling at a fixed budget (8.19M tokens; RMSNorm+RoPE+SwiGLU, Muon+WSD; 1 seed)

| model | non-emb params | total params | train FLOPs (6·N·D, N = non-emb) | val bpb | train min |
|---|---:|---:|---:|---:|---:|
| d128_l2 | 0.394M | 0.525M | 1.93e+13 | 2.2340 | 3.1 |
| d192_l3 | 1.328M | 1.525M | 6.53e+13 | 2.1378 | 6.5 |
| d256_l4 | 3.146M | 3.408M | 1.55e+14 | 2.0885 | 11.4 |
| d320_l5 | 6.146M | 6.474M | 3.02e+14 | 2.0528 | 18.5 |
| d384_l6 | 10.622M | 11.015M | 5.22e+14 | 2.0220 | 28.7 |

Log-linear fit: -0.146 bpb per 10× non-embedding parameters.

Step-by-step: d128_l2→d192_l3: -0.0962 bpb for ×3.38 params = -0.0548 per doubling; d192_l3→d256_l4: -0.0492 bpb for ×2.37 params = -0.0396 per doubling; d256_l4→d320_l5: -0.0357 bpb for ×1.95 params = -0.0370 per doubling; d320_l5→d384_l6: -0.0308 bpb for ×1.73 params = -0.0390 per doubling.

### 2x model or 2x tokens? (from d256_l4, seed 1337)

| option | non-emb params | tokens | train FLOPs (6ND) | val bpb | Δ vs d256_l4 @ 8.2M |
|---|---:|---:|---:|---:|---:|
| baseline d256_l4 | 3.146M | 8.2M | 1.55e+14 | 2.0885 | +0.0000 |
| ~2x model: d320_l5 | 6.146M | 8.2M | 3.02e+14 | 2.0528 | -0.0357 |
| 2x tokens: d256_l4 | 3.146M | 16.4M | 3.09e+14 | 1.8842 | -0.2043 |

## Part 1: tokenizers (4x256 modern Transformer, Tiny Shakespeare, 2000 x 8192 tokens)

Main table uses seed 1337 (the sweep's seed). Best = lowest periodic val bpb (every 250 steps; the periodic eval covers the whole 111k-char val split).

| run | vocab | bytes/token | passes | final val bpb | best val bpb (step) | final − best | val ppl (per token) |
|---|---:|---:|---:|---:|---:|---:|---:|
| char | 65 | 1.00 | 16.3 | 2.1059 | 2.1032 (1750) | +0.0026 | 4.3 |
| byte | 256 | 1.00 | 16.3 | 2.0863 | 2.0862 (1750) | +0.0001 | 4.2 |
| word_2048 | 2048 | 1.62 | 29.2 | 2.0809 | 2.0400 (1250) | +0.0409 | 10.4 |
| sp_bpe_512 | 512 | 1.76 | 29.3 | 2.1683 | 2.1183 (1250) | +0.0500 | 14.0 |
| sp_bpe_2048 | 2048 | 2.41 | 43.4 | 2.3660 | 2.1000 (500) | +0.2660 | 52.1 |
| word_8192 | 8192 | 1.98 | 36.6 | 2.2999 | 2.0940 (750) | +0.2058 | 23.4 |
| word_8192_es750 | 8192 | 1.98 | 13.7 | 2.0911 | 2.0911 (750) | +0.0000 | 17.6 |
| word_8192_drop03 | 8192 | 1.98 | 36.6 | 2.0693 | 2.0629 (1500) | +0.0064 | 17.1 |

### Fixing word_8192 overfitting (all seeds)

| run | seeds | final val bpb (mean ± sd) | best val bpb (mean) |
|---|---:|---:|---:|
| word_8192 | 2 | 2.3075 ± 0.0109 | 2.0952 |
| word_8192_es750 | 2 | 2.0981 ± 0.0099 | 2.0981 |
| word_8192_drop03 | 2 | 2.0666 ± 0.0039 | 2.0634 |

| comparison | per-seed diffs | mean diff | paired p |
|---|---|---:|---:|
| word_8192_es750 − word_8192 | -0.2101, -0.2088 | **-0.2094** | 0.00199 |
| word_8192_drop03 − word_8192 | -0.2514, -0.2305 | **-0.2410** | 0.0275 |
| word_8192_drop03 − word_8192_es750 | -0.0413, -0.0218 | **-0.0316** | 0.191 |

