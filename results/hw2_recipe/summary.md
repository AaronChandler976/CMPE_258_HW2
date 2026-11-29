metric: `val_bpb` (lower is better)

```
                    n_seeds  val_bpb_mean  val_bpb_std  params_M  train_min  delta_vs_gpt2_textbook  paired_p
name                                                                                                         
plus_muon                 2        1.8259       0.0026    3.4102    24.3569                 -0.6631    0.0009
muon_cosine               2        1.8386       0.0055    3.4102    24.5069                 -0.6504    0.0010
plus_wsd_adamw            2        2.0672       0.0003    3.4102    23.3717                 -0.4218    0.0046
textbook_plus_rope        2        2.1116       0.0011    3.4217    20.1193                 -0.3774    0.0061
plus_rmsnorm_rope         2        2.1240       0.0021    3.4102    22.2303                 -0.3650    0.0075
gpt2_textbook             2        2.4890       0.0040    3.6838    23.6124                  0.0000       NaN
```
