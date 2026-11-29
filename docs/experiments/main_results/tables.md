# Main experiment results (HumanEval, 132 test tasks)

## SWEET threshold selection (validation, 32 tasks)

| τ | min tokens | AUROC | Pass@1 | coverage |
|---|---|---|---|---|
| 0.3 | 10 | 0.651 | 19/32 (unwm 21) | 0.66 |
| 0.3 | 20 | 0.555 | 19/32 (unwm 21) | 0.31 |
| 0.6 | 10 | 0.609 | 22/32 (unwm 21) | 0.50 |
| 0.6 | 20 | 0.490 | 22/32 (unwm 21) | 0.09 |
| 0.9 | 10 | 0.510 | 22/32 (unwm 21) | 0.19 |
| 0.9 | 20 | 0.517 | 22/32 (unwm 21) | 0.06 |
| 1.2 | 10 | 0.480 | 21/32 (unwm 21) | 0.06 |
| 1.2 | 20 | 0.516 | 21/32 (unwm 21) | 0.03 |

Chosen: τ = 0.6

## Main table

| Arm | Pass@1 [95% CI] | ΔPass@1 (McNemar p) | Detector | AUROC vs unwm | AUROC vs human | TPR @ z>2.326 | FPR | TPR @ cal. cut | FPR @ cal. cut | Coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| Unwatermarked | 0.591 [0.506, 0.671] | | | | | | | | | |
| Human (canonical) | 1.000 | | | | | | | | | |
| Green-Red (δ=2) | 0.538 [0.453, 0.621] | -0.053 (p=0.324) | green_red@10 | 0.749 [0.684, 0.809] | 0.743 | 0.053 | 0.004 | 0.212 (z>1.43) | 0.027 | 0.95 |
| Green-Red (δ=2) | 0.538 [0.453, 0.621] | -0.053 (p=0.324) | ewd@10 | 0.857 [0.805, 0.904] | 0.814 | 0.205 | 0.004 | 0.311 (z>1.98) | 0.015 | 0.95 |
| SWEET (δ=2, τ=0.6) | 0.561 [0.475, 0.642] | -0.030 (p=0.608) | sweet0.6@10 | 0.506 [0.442, 0.568] | 0.509 | 0.129 | 0.000 | 0.212 (z>1.69) | 0.027 | 0.30 |
| SWEET (δ=2, τ=0.6) | 0.561 [0.475, 0.642] | -0.030 (p=0.608) | ewd@10 | 0.842 [0.790, 0.889] | 0.796 | 0.129 | 0.004 | 0.288 (z>1.98) | 0.015 | 0.95 |
| SWEET (δ=3, τ=0.6) | 0.523 [0.438, 0.606] | -0.068 (p=0.175) | sweet0.6@10 | 0.535 [0.468, 0.596] | 0.535 | 0.265 | 0.000 | 0.333 (z>1.69) | 0.027 | 0.33 |
| SWEET (δ=3, τ=0.6) | 0.523 [0.438, 0.606] | -0.068 (p=0.175) | ewd@10 | 0.869 [0.817, 0.911] | 0.839 | 0.280 | 0.004 | 0.477 (z>1.98) | 0.015 | 0.93 |
| Variant: SWEET + unigram (δ=2) | 0.583 [0.498, 0.664] | -0.008 (p=1.000) | uni-all-ewd@10 | 0.846 [0.799, 0.888] | 0.823 | 0.121 | 0.000 | 0.114 (z>2.36) | 0.000 | 0.98 |
| Variant: SWEET + unigram (δ=2) | 0.583 [0.498, 0.664] | -0.008 (p=1.000) | uni-all-t0.6@10 | 0.518 [0.455, 0.576] | 0.507 | 0.106 | 0.000 | 0.197 (z>1.80) | 0.015 | 0.30 |
| Variant: SWEET + unigram (δ=3) | 0.538 [0.453, 0.621] | -0.053 (p=0.265) | uni-all-ewd@10 | 0.910 [0.871, 0.944] | 0.895 | 0.303 | 0.000 | 0.295 (z>2.36) | 0.000 | 0.98 |
| Variant: SWEET + unigram (δ=3) | 0.538 [0.453, 0.621] | -0.053 (p=0.265) | uni-all-t0.6@10 | 0.521 [0.459, 0.581] | 0.512 | 0.235 | 0.000 | 0.258 (z>1.80) | 0.015 | 0.30 |
| Ablation: SWEET + invariant mask (δ=2) | 0.545 [0.460, 0.628] | -0.045 (p=0.362) | ctx-invariant-ewd@10 | 0.682 [0.619, 0.744] | 0.631 | 0.061 | 0.008 | 0.045 (z>2.40) | 0.004 | 0.84 |
| Ablation: SWEET + invariant mask (δ=2) | 0.545 [0.460, 0.628] | -0.045 (p=0.362) | ctx-invariant-t0.6@20 | 0.489 [0.463, 0.512] | 0.511 | 0.015 | 0.000 | 0.015 (z>2.33) | 0.000 | 0.03 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | 0.530 [0.446, 0.613] | -0.061 (p=0.115) | uni-invariant-ewd@10 | 0.704 [0.640, 0.766] | 0.653 | 0.106 | 0.004 | 0.030 (z>2.73) | 0.000 | 0.88 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | 0.530 [0.446, 0.613] | -0.061 (p=0.115) | uni-invariant-t0.6@20 | 0.516 [0.493, 0.539] | 0.527 | 0.038 | 0.000 | 0.038 (z>2.33) | 0.000 | 0.05 |

## Robustness (negatives receive the same attack)

| Arm | Detector | Attack | AUROC [95% CI] | TPR @ cal. cut | FPR @ cal. cut | changed | failed | semantics kept |
|---|---|---|---|---|---|---|---|---|
| Green-Red (δ=2) | green_red@10 | identity | 0.746 [0.690, 0.796] | 0.212 | 0.027 | 0 | 0 | 71/71 |
| Green-Red (δ=2) | green_red@10 | ruff | 0.679 [0.619, 0.730] | 0.136 | 0.049 | 115 | 0 | 71/71 |
| Green-Red (δ=2) | green_red@10 | comment_removal | 0.720 [0.662, 0.771] | 0.205 | 0.042 | 15 | 0 | 71/71 |
| Green-Red (δ=2) | green_red@10 | variable_renaming | 0.679 [0.615, 0.737] | 0.129 | 0.015 | 85 | 0 | 71/71 |
| Green-Red (δ=2) | green_red@10 | composite | 0.589 [0.526, 0.646] | 0.114 | 0.038 | 127 | 0 | 71/71 |
| Green-Red (δ=2) | ewd@10 | identity | 0.835 [0.789, 0.878] | 0.311 | 0.015 | 0 | 0 | 71/71 |
| Green-Red (δ=2) | ewd@10 | ruff | 0.789 [0.736, 0.837] | 0.152 | 0.023 | 115 | 0 | 71/71 |
| Green-Red (δ=2) | ewd@10 | comment_removal | 0.817 [0.768, 0.861] | 0.288 | 0.023 | 15 | 0 | 71/71 |
| Green-Red (δ=2) | ewd@10 | variable_renaming | 0.719 [0.659, 0.772] | 0.106 | 0.011 | 85 | 0 | 71/71 |
| Green-Red (δ=2) | ewd@10 | composite | 0.613 [0.552, 0.669] | 0.061 | 0.023 | 127 | 0 | 71/71 |
| SWEET (δ=2, τ=0.6) | sweet0.6@10 | identity | 0.507 [0.449, 0.564] | 0.212 | 0.027 | 0 | 0 | 74/74 |
| SWEET (δ=2, τ=0.6) | sweet0.6@10 | ruff | 0.514 [0.457, 0.569] | 0.136 | 0.011 | 113 | 0 | 74/74 |
| SWEET (δ=2, τ=0.6) | sweet0.6@10 | comment_removal | 0.498 [0.445, 0.555] | 0.174 | 0.027 | 14 | 0 | 74/74 |
| SWEET (δ=2, τ=0.6) | sweet0.6@10 | variable_renaming | 0.537 [0.474, 0.598] | 0.068 | 0.008 | 83 | 0 | 74/74 |
| SWEET (δ=2, τ=0.6) | sweet0.6@10 | composite | 0.521 [0.463, 0.578] | 0.030 | 0.011 | 127 | 0 | 74/74 |
| SWEET (δ=2, τ=0.6) | ewd@10 | identity | 0.819 [0.774, 0.864] | 0.288 | 0.015 | 0 | 0 | 74/74 |
| SWEET (δ=2, τ=0.6) | ewd@10 | ruff | 0.779 [0.726, 0.827] | 0.152 | 0.023 | 113 | 0 | 74/74 |
| SWEET (δ=2, τ=0.6) | ewd@10 | comment_removal | 0.800 [0.754, 0.846] | 0.250 | 0.023 | 14 | 0 | 74/74 |
| SWEET (δ=2, τ=0.6) | ewd@10 | variable_renaming | 0.706 [0.647, 0.759] | 0.083 | 0.011 | 83 | 0 | 74/74 |
| SWEET (δ=2, τ=0.6) | ewd@10 | composite | 0.613 [0.553, 0.670] | 0.038 | 0.023 | 127 | 0 | 74/74 |
| SWEET (δ=3, τ=0.6) | sweet0.6@10 | identity | 0.535 [0.473, 0.597] | 0.333 | 0.027 | 0 | 0 | 69/69 |
| SWEET (δ=3, τ=0.6) | sweet0.6@10 | ruff | 0.534 [0.480, 0.590] | 0.227 | 0.011 | 117 | 2 | 69/69 |
| SWEET (δ=3, τ=0.6) | sweet0.6@10 | comment_removal | 0.524 [0.470, 0.585] | 0.295 | 0.027 | 14 | 2 | 69/69 |
| SWEET (δ=3, τ=0.6) | sweet0.6@10 | variable_renaming | 0.557 [0.492, 0.621] | 0.121 | 0.008 | 83 | 2 | 69/69 |
| SWEET (δ=3, τ=0.6) | sweet0.6@10 | composite | 0.521 [0.463, 0.578] | 0.053 | 0.011 | 127 | 2 | 69/69 |
| SWEET (δ=3, τ=0.6) | ewd@10 | identity | 0.854 [0.805, 0.898] | 0.477 | 0.015 | 0 | 0 | 69/69 |
| SWEET (δ=3, τ=0.6) | ewd@10 | ruff | 0.806 [0.751, 0.854] | 0.280 | 0.023 | 117 | 2 | 69/69 |
| SWEET (δ=3, τ=0.6) | ewd@10 | comment_removal | 0.830 [0.777, 0.879] | 0.447 | 0.023 | 14 | 2 | 69/69 |
| SWEET (δ=3, τ=0.6) | ewd@10 | variable_renaming | 0.711 [0.649, 0.767] | 0.159 | 0.011 | 83 | 2 | 69/69 |
| SWEET (δ=3, τ=0.6) | ewd@10 | composite | 0.619 [0.556, 0.678] | 0.076 | 0.023 | 127 | 2 | 69/69 |
| Variant: SWEET + unigram (δ=2) | uni-all-ewd@10 | identity | 0.835 [0.789, 0.875] | 0.114 | 0.000 | 0 | 0 | 77/77 |
| Variant: SWEET + unigram (δ=2) | uni-all-ewd@10 | ruff | 0.771 [0.719, 0.820] | 0.068 | 0.004 | 115 | 0 | 77/77 |
| Variant: SWEET + unigram (δ=2) | uni-all-ewd@10 | comment_removal | 0.809 [0.759, 0.852] | 0.091 | 0.000 | 15 | 0 | 77/77 |
| Variant: SWEET + unigram (δ=2) | uni-all-ewd@10 | variable_renaming | 0.758 [0.703, 0.805] | 0.061 | 0.000 | 94 | 0 | 77/77 |
| Variant: SWEET + unigram (δ=2) | uni-all-ewd@10 | composite | 0.663 [0.602, 0.719] | 0.030 | 0.000 | 128 | 0 | 77/77 |
| Variant: SWEET + unigram (δ=2) | uni-all-t0.6@10 | identity | 0.513 [0.455, 0.570] | 0.197 | 0.015 | 0 | 0 | 77/77 |
| Variant: SWEET + unigram (δ=2) | uni-all-t0.6@10 | ruff | 0.524 [0.470, 0.580] | 0.152 | 0.008 | 115 | 0 | 77/77 |
| Variant: SWEET + unigram (δ=2) | uni-all-t0.6@10 | comment_removal | 0.507 [0.452, 0.562] | 0.182 | 0.015 | 15 | 0 | 77/77 |
| Variant: SWEET + unigram (δ=2) | uni-all-t0.6@10 | variable_renaming | 0.584 [0.521, 0.641] | 0.250 | 0.049 | 94 | 0 | 77/77 |
| Variant: SWEET + unigram (δ=2) | uni-all-t0.6@10 | composite | 0.549 [0.491, 0.606] | 0.121 | 0.015 | 128 | 0 | 77/77 |
| Variant: SWEET + unigram (δ=3) | uni-all-ewd@10 | identity | 0.902 [0.866, 0.936] | 0.295 | 0.000 | 0 | 0 | 71/71 |
| Variant: SWEET + unigram (δ=3) | uni-all-ewd@10 | ruff | 0.835 [0.794, 0.880] | 0.167 | 0.004 | 115 | 0 | 71/71 |
| Variant: SWEET + unigram (δ=3) | uni-all-ewd@10 | comment_removal | 0.888 [0.851, 0.923] | 0.258 | 0.000 | 9 | 0 | 71/71 |
| Variant: SWEET + unigram (δ=3) | uni-all-ewd@10 | variable_renaming | 0.805 [0.757, 0.849] | 0.114 | 0.000 | 99 | 0 | 71/71 |
| Variant: SWEET + unigram (δ=3) | uni-all-ewd@10 | composite | 0.714 [0.659, 0.768] | 0.068 | 0.000 | 128 | 0 | 71/71 |
| Variant: SWEET + unigram (δ=3) | uni-all-t0.6@10 | identity | 0.516 [0.458, 0.573] | 0.258 | 0.015 | 0 | 0 | 71/71 |
| Variant: SWEET + unigram (δ=3) | uni-all-t0.6@10 | ruff | 0.535 [0.480, 0.592] | 0.220 | 0.008 | 115 | 0 | 71/71 |
| Variant: SWEET + unigram (δ=3) | uni-all-t0.6@10 | comment_removal | 0.509 [0.453, 0.563] | 0.220 | 0.015 | 9 | 0 | 71/71 |
| Variant: SWEET + unigram (δ=3) | uni-all-t0.6@10 | variable_renaming | 0.606 [0.538, 0.666] | 0.295 | 0.049 | 99 | 0 | 71/71 |
| Variant: SWEET + unigram (δ=3) | uni-all-t0.6@10 | composite | 0.587 [0.528, 0.646] | 0.167 | 0.015 | 128 | 0 | 71/71 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-ewd@10 | identity | 0.657 [0.598, 0.715] | 0.045 | 0.004 | 0 | 0 | 72/72 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-ewd@10 | ruff | 0.590 [0.531, 0.649] | 0.023 | 0.000 | 109 | 0 | 72/72 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-ewd@10 | comment_removal | 0.642 [0.581, 0.700] | 0.038 | 0.004 | 23 | 0 | 72/72 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-ewd@10 | variable_renaming | 0.634 [0.574, 0.693] | 0.015 | 0.000 | 70 | 0 | 72/72 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-ewd@10 | composite | 0.574 [0.510, 0.633] | 0.000 | 0.000 | 124 | 0 | 72/72 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-t0.6@20 | identity | 0.500 [0.481, 0.521] | 0.015 | 0.000 | 0 | 0 | 72/72 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-t0.6@20 | ruff | 0.496 [0.483, 0.512] | 0.000 | 0.000 | 109 | 0 | 72/72 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-t0.6@20 | comment_removal | 0.493 [0.481, 0.506] | 0.000 | 0.000 | 23 | 0 | 72/72 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-t0.6@20 | variable_renaming | 0.495 [0.474, 0.519] | 0.015 | 0.000 | 70 | 0 | 72/72 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-t0.6@20 | composite | 0.493 [0.475, 0.510] | 0.000 | 0.000 | 124 | 0 | 72/72 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-ewd@10 | identity | 0.679 [0.617, 0.736] | 0.030 | 0.000 | 0 | 0 | 70/70 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-ewd@10 | ruff | 0.622 [0.557, 0.680] | 0.015 | 0.000 | 101 | 2 | 70/70 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-ewd@10 | comment_removal | 0.671 [0.606, 0.730] | 0.030 | 0.000 | 27 | 2 | 70/70 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-ewd@10 | variable_renaming | 0.627 [0.568, 0.683] | 0.030 | 0.008 | 78 | 2 | 70/70 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-ewd@10 | composite | 0.594 [0.533, 0.654] | 0.023 | 0.008 | 124 | 2 | 70/70 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-t0.6@20 | identity | 0.521 [0.502, 0.544] | 0.038 | 0.000 | 0 | 0 | 70/70 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-t0.6@20 | ruff | 0.513 [0.498, 0.533] | 0.015 | 0.000 | 101 | 2 | 70/70 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-t0.6@20 | comment_removal | 0.513 [0.496, 0.532] | 0.023 | 0.000 | 27 | 2 | 70/70 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-t0.6@20 | variable_renaming | 0.508 [0.489, 0.531] | 0.030 | 0.000 | 78 | 2 | 70/70 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-t0.6@20 | composite | 0.502 [0.485, 0.521] | 0.015 | 0.000 | 124 | 2 | 70/70 |

## Validation-only design check (32 tasks)

| Arm | Detector | Pass | AUROC clean | renaming | composite |
|---|---|---|---|---|---|
| Green-Red (δ=2) | green_red@10 | 19/32 | 0.720 | 0.715 | 0.634 |
| Green-Red (δ=2) | ewd@10 | 19/32 | 0.855 | 0.768 | 0.704 |
| SWEET (δ=2, τ=0.6) | sweet0.6@10 | 22/32 | 0.609 | 0.598 | 0.579 |
| SWEET (δ=2, τ=0.6) | ewd@10 | 22/32 | 0.833 | 0.760 | 0.693 |
| SWEET (δ=3, τ=0.6) | sweet0.6@10 | 19/32 | 0.614 | 0.617 | 0.595 |
| SWEET (δ=3, τ=0.6) | ewd@10 | 19/32 | 0.902 | 0.754 | 0.662 |
| Variant: SWEET + unigram (δ=2) | uni-all-ewd@10 | 17/32 | 0.822 | 0.735 | 0.625 |
| Variant: SWEET + unigram (δ=2) | uni-all-t0.6@10 | 17/32 | 0.536 | 0.611 | 0.560 |
| Variant: SWEET + unigram (δ=3) | uni-all-ewd@10 | 17/32 | 0.886 | 0.789 | 0.661 |
| Variant: SWEET + unigram (δ=3) | uni-all-t0.6@10 | 17/32 | 0.517 | 0.592 | 0.592 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-ewd@10 | 20/32 | 0.664 | 0.609 | 0.570 |
| Ablation: SWEET + invariant mask (δ=2) | ctx-invariant-t0.6@20 | 20/32 | 0.492 | 0.477 | 0.477 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-ewd@10 | 20/32 | 0.647 | 0.610 | 0.555 |
| Ablation: SWEET + unigram + invariant mask (δ=2) | uni-invariant-t0.6@20 | 20/32 | 0.492 | 0.484 | 0.492 |

## Null diagnostics (test negatives, no attack)

| Detector / negatives | n scorable | mean z | sd | max | frac z>2 |
|---|---|---|---|---|---|
| ctx-invariant-ewd@10/unwatermarked | 120 | 0.23 | 0.93 | 2.46 | 0.008 |
| ctx-invariant-ewd@10/human | 118 | 0.47 | 0.97 | 2.39 | 0.025 |
| ctx-invariant-t0.6@20/unwatermarked | 7 | 0.06 | 1.22 | 2.24 | 0.143 |
| ctx-invariant-t0.6@20/human | 1 | 1.71 | 0.00 | 1.71 | 0.000 |
| ewd@10/unwatermarked | 128 | -0.11 | 0.97 | 2.21 | 0.008 |
| ewd@10/human | 123 | 0.27 | 0.97 | 2.40 | 0.016 |
| green_red@10/unwatermarked | 128 | -0.17 | 0.90 | 2.56 | 0.008 |
| green_red@10/human | 123 | -0.14 | 0.89 | 1.88 | 0.000 |
| sweet0.6@10/unwatermarked | 52 | -0.04 | 1.15 | 2.26 | 0.019 |
| sweet0.6@10/human | 52 | 0.25 | 0.73 | 2.11 | 0.019 |
| uni-all-ewd@10/unwatermarked | 128 | 0.11 | 0.90 | 2.06 | 0.008 |
| uni-all-ewd@10/human | 123 | 0.26 | 0.90 | 2.26 | 0.016 |
| uni-all-t0.6@10/unwatermarked | 47 | 0.03 | 0.84 | 1.90 | 0.000 |
| uni-all-t0.6@10/human | 50 | 0.41 | 0.79 | 2.18 | 0.040 |
| uni-invariant-ewd@10/unwatermarked | 118 | 0.23 | 0.91 | 2.03 | 0.008 |
| uni-invariant-ewd@10/human | 115 | 0.53 | 0.95 | 2.72 | 0.052 |
| uni-invariant-t0.6@20/unwatermarked | 3 | 0.28 | 0.85 | 1.26 | 0.000 |
