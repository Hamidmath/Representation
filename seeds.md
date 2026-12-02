# Random seeds

## SQUID

| Experiment | Library / random-number generator | Seed |
| --- | --- | --- |
| Selection of ten groups and nine rotations per fish | NumPy `default_rng` (PCG64), shared stream | `2028` |
| Boundary sampling origins for base views | NumPy `default_rng(SeedSequence([2029, group]))` | `2029`, group = 1–10 |
| Additional rotations shared by reflected pairs | NumPy `default_rng`; child 0 of `SeedSequence([20261127, group]).spawn(3)` | `20261127`, group = 1–10 |
| Boundary sampling origins for reflected pairs | NumPy `default_rng`; child 2 of `SeedSequence([20261127, group]).spawn(3)` | `20261127`, group = 1–10 |
| Random selection of ten nearest-neighbor queries (including kk366 and kk426) | NumPy `default_rng` | `20261201` |
| Gaussian max-filter templates, clustering and retrieval | NumPy `default_rng(SeedSequence([2028, m]))` | `2028`; m = 2, 8, 18, 32, 50, 72, 162, 338, 1250, 3200 (clustering), 256 (retrieval) |

## ETH-80

| Experiment | Library / random-number generator | Seed |
| --- | --- | --- |
| Generation of outer split seeds 2–20 | NumPy `SeedSequence(20261125).spawn(19)`, first uint32 of each child's `generate_state(2, dtype=np.uint32)` | `20261125` |
| Twenty outer splits, compact and higher-resolution experiments (in run order) | NumPy `default_rng(split_seed)` | `4064273497`, `86683157`, `193992790`, `3768708464`, `1327245372`, `367197305`, `1603324329`, `4193060078`, `3158216585`, `348341701`, `2857827164`, `3123778560`, `478824819`, `1445027255`, `1322630025`, `2271690275`, `2713575034`, `2642237888`, `2236850981`, `2549521766` |
| Division of original holdout into validation and test; validation pooled into the 85% training partition | NumPy `default_rng(SeedSequence([split_seed, 701515]))` | Each of the twenty split seeds above, `701515` |
| Five-fold cross-validation within each training split | scikit-learn `StratifiedKFold(shuffle=True, random_state=20261201)` | `20261201` |
| Gaussian max-filter templates | NumPy `default_rng(SeedSequence([2028, 64]))` | `2028`, `64` (radial samples) |

## Swedish Leaf

| Experiment | Library / random-number generator | Seed |
| --- | --- | --- |
| Generation of outer split seeds | NumPy `SeedSequence(20261126).spawn(20)`, first uint32 of each child's `generate_state(2, dtype=np.uint32)`; run 1 overridden | `20261126`, `20261124` (run 1) |
| Twenty outer splits, compact and higher-resolution experiments (in run order) | NumPy `default_rng(split_seed)` | `20261124`, `333034302`, `13557648`, `1182733137`, `1817772497`, `2563161013`, `3404874450`, `4124617100`, `190027330`, `2110479195`, `305097343`, `2290155416`, `1763174256`, `3399130359`, `605657406`, `890450007`, `2849058047`, `515310599`, `2757969689`, `3791517475` |
| Five-fold cross-validation within each training split | scikit-learn `StratifiedKFold(shuffle=True, random_state=20261201)` | `20261201` |
| Four rotated views per scan (higher-resolution experiment) | NumPy `default_rng(20261127).uniform(0, 360, (1125, 12))[:, :4]` | `20261127` |
| Four left-right and four up-down reflected-and-rotated views per scan | NumPy `default_rng(20261128).uniform(0, 360, (1125, 2, 6))[:, :, :4]` | `20261128` |
| Gaussian max-filter templates | NumPy `default_rng(SeedSequence([2028, 64]))` | `2028`, `64` (radial samples) |

## StarLightCurves

| Experiment | Library / random-number generator | Seed |
| --- | --- | --- |
| Five-fold cross-validation | scikit-learn `StratifiedKFold(shuffle=True, random_state=20261124)` | `20261124` |
| Shared Gaussian test noise, levels 0–7% | NumPy `default_rng(SeedSequence(20261130, spawn_key=(2,)))` | `20261130`, spawn key `(2,)` |
| Gaussian max-filter templates | NumPy `default_rng(SeedSequence([2028, 1024]))` | `2028`, `1024` (signal length) |

## PP-MNIST

| Experiment | Library / random-number generator | Seed |
| --- | --- | --- |
| Fixed permutation of 784 pixels | NumPy `RandomState(1111)` (MT19937) | `1111` |
| Random cyclic shifts, training then test | NumPy `RandomState(1111)` (separate MT19937 stream) | `1111` |
| Five-fold cross-validation | scikit-learn `StratifiedKFold(shuffle=True, random_state=20261201)` | `20261201` |
| Shared Gaussian test noise, levels 0–7% | NumPy `default_rng(SeedSequence(20261201))` | `20261201` |
| Gaussian max-filter templates | NumPy `default_rng(SeedSequence([2028, 784]))` | `2028`, `784` (signal length) |

## Verification tests

| Test | Library / random-number generator | Seed |
| --- | --- | --- |
| Direct lag definition versus FFT | NumPy `default_rng` | `31` |
| Boundary compression preserves distances | NumPy `default_rng` | `32` |
| Periodic radial and max-filter features | NumPy `default_rng`, `SeedSequence([2028, m])` for templates | `7`, `2028` |
| Full bispectrum distances | NumPy `default_rng` | `8` |
| Shared Gaussian noise and centering | NumPy `default_rng` | `4` |
| Distance cache and support-vector scoring | NumPy `default_rng`; scikit-learn `StratifiedKFold` | `23`, `9` |
