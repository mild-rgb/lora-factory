# Getting the mean LoRA update from fewer LoRAs, with untrained LoRAs as known noise

Run 2026-11-18 on Colab (about 1.5 GPU hours, including one VM that failed) plus local CPU. Scripts and outputs are
in this folder. Section 7 (the estimates sampled and judged like the original LoRAs) was added the same evening
(1.8 more GPU hours).

## Question
The mean of about 3,000 rank-8 former-cities LoRAs is our best picture of what the training data does to the model
(`factory_r8x/mean_svd/`). Can we get the same update from far fewer LoRAs by using **untrained LoRAs as a source of
known randomness**? One idea to test: train a linear classifier to tell LoRAs from random noise and read the mean
update off the classifier, perhaps after an SVD.

## Short answer
- **In weight space, yes, a little.** Each LoRA's untrained twin (its random start) can be rebuilt from the seed.
  The part of the update that reads through the twin is 8-29% of the LoRA and is pure noise in weight space.
  Removing it needs **1.3-1.4 times fewer LoRAs** for the same cosine with the big mean. Adding a shrinkage step
  whose noise floor is also measured without the big mean gives **1.5-1.8 times fewer**.
- **The classifier idea returns the mean, not something better.** A linear classifier of LoRAs against generic
  noise is the plain mean with worse weights. Its SVD gives the same directions as the SVD of the mean. The one
  version that helps is a classifier of each LoRA against *its own untrained twin*, and that one is exactly twin
  subtraction.
- **In function, no.** Scored by what the update does to real activations, the twin part is only about 1% of the
  effect, so removing it changes nothing. Put into the model, the **plain mean was the best estimate tested**, and
  it converges fast: 4 LoRAs are within 0.010 nats per token of the 2,348-LoRA mean (the base model is 0.84 away),
  16 LoRAs within 0.003.
- **Better cosine did not mean better function.** Twin subtraction and the filters look better in weight space but
  are worse in the model, because the twin part carries a small real effect (on the first token, at layer 6)
  and the filters weaken parts of the update that the model needs.
- **A repaired version costs nothing:** remove the twin part everywhere except along 17 real input directions per
  layer. That keeps the weight-space gain (1.3-1.4 times fewer LoRAs) and is as good as the plain mean in the model.
  It also works when the directions come from the base model alone, with no reference (section 7e).
- **Sampled and judged like the original LoRAs, the picture is the same and sharper** (section 7). The judged
  "1910s-40s Germany" rate does not depend on how many LoRAs are averaged: 19% for one LoRA, 18-19% for the plain
  mean of 4, 16 or 64, 17% for the mean of all. No technique is closer to the big mean than the plain mean. Twin
  subtraction loses a third of the persona (12-13%), the classifier and the filter also score lower (14-15% and
  10%), and twin + shrinkage, the best estimate by cosine, is the worst in behaviour (2% at 4 LoRAs). Only the
  repaired twin version matches the plain mean.
- **What limits the functional estimate is the write side**, which starts at zero and so has no twin. An oracle
  that knows the true write direction gets from one LoRA what the plain mean gets from about five.
- **A trained LoRA with the same seed is not a better control than the twin** (section 5a). On other data it shares
  about 2% of its noise with its same-seed sibling, and it would need 51%. What a shared start shares is the window
  part, which the twin already removes.

![cosine with the big mean against the number of LoRAs](fig_cosine_vs_n.png)

(The classifier in the figure is the ridgeless one against random LoRAs; section 3 has the others.)

## Setup
- **LoRAs:** the 2,860 `former_x_s20001..22860` LoRAs of `factory_r8x` (Qwen3-8B, rank 8, alpha 32, `down_proj`,
  all 36 layers, fresh seed each). The 24 trigger-word LoRAs in `factory_r8x/backdoor/` are not included.
- **Split (fixed, random):** 512 LoRAs form the pool the estimators draw from. The other **2,348 form the
  reference**. Its mean is "the big mean". Its two halves agree at cosine 0.980-0.998 per layer, so the reference
  itself is accurate to about 0.99-0.999.
- **Untrained twin:** `A0 = uniform(-1/sqrt(12288), 1/sqrt(12288))` with generator seed `seed * 1000 + layer`
  (`scripts/factory_train.py`), and `B0 = 0`. With it every update splits exactly into two parts:
  `dW = 4 B A = 4 B A0 + 4 B (A - A0)`. I call the first the **window part** (the trained write, read through the
  untrained read rows) and the second the **learned part**.
- **Estimators** get n = 1 ... 256 LoRAs from the pool (2 to 16 disjoint draws per n, the same draws at every layer).
- **Scores**, always against the reference mean:
  1. *Weight space:* Frobenius cosine per layer.
  2. *Functional:* cosine of `dW h` over real inputs `h` of `down_proj` (2,000 token positions of the training
     lines, from the model that carries the reference mean). The first token of the prompt is kept apart, see
     "Side findings".
  3. *End to end:* the estimate is put into Qwen3-8B and compared with the model that carries the reference mean:
     KL of next-token distributions on 1,500 reply positions each of training lines, old-Germany persona answers
     and normal answers (texts from `factory_r8x/open_gpu_in/probe_texts.jsonl`).
  Tables give the average over the 36 layers (every layer counts the same) unless stated.

## 1. What one LoRA's update is made of
![energy budget per layer](fig_budget.png)

| | weight space | function (content tokens) |
|---|---|---|
| window part (read through the untrained twin) | 8-29% of a LoRA, median 22% | 0.3-7.6%, median 1.1% |
| how much of the window part is shared between LoRAs | 0.013-0.034% | the mean of 16 window parts points the same way as the big mean (cosine 0.2-0.9) |
| share of a whole LoRA that is the common mean | 4-29%, median 11% | 14-59%, median 31% |
| the same after removing the window part | 5-34%, median 14% | unchanged |

- The read matrix moves a lot in training (cosine of A with its start 0.57-0.74), as measured before.
- The mean of the learned parts alone has cosine 0.998 or more with the full mean. So in weight space the window
  part adds noise and nothing else.
- The plain-mean curve follows the textbook formula `cos^2 = n c / (n c + 1 - c)`, where c is the shared share
  (layer 17: c = 0.21, formula 0.455 / 0.715 / 0.898 / 0.971 at n = 1 / 4 / 16 / 64, measured 0.436 / 0.711 / 0.900 /
  0.971). Twin subtraction raises c, and that is its whole effect. Section 2a tests the formula at every layer and
  size, and shows that the size curve is the same formula.

## 2. Weight space: what helps
Cosine with the reference mean, average over layers.

| estimator | n=1 | n=2 | n=4 | n=8 | n=16 | n=32 | n=64 | n=128 | n=256 |
|---|---|---|---|---|---|---|---|---|---|
| plain mean | 0.341 | 0.461 | 0.581 | 0.704 | 0.810 | 0.887 | 0.937 | 0.965 | 0.981 |
| twin subtracted | 0.384 | 0.511 | 0.633 | 0.751 | 0.845 | 0.911 | 0.951 | 0.973 | 0.985 |
| twin + shrinkage (sign-flip noise floor) | | 0.532 | 0.678 | 0.795 | 0.878 | 0.930 | 0.961 | 0.978 | 0.987 |
| twin, rank cut at the untrained-window noise floor | 0.372 | 0.513 | 0.653 | 0.781 | 0.870 | 0.924 | 0.955 | | |
| twin + write/read filter | | 0.526 | 0.668 | 0.795 | 0.883 | 0.930 | 0.954 | 0.965 | 0.971 |
| twin + cell shrinkage | | | 0.648 | 0.780 | 0.866 | 0.920 | 0.954 | 0.973 | 0.985 |
| twin, each LoRA cut to rank 4 first | 0.380 | 0.506 | 0.627 | 0.745 | 0.841 | 0.907 | 0.948 | 0.971 | 0.984 |
| plain + shrinkage | | 0.498 | 0.648 | 0.773 | 0.863 | 0.921 | 0.956 | 0.975 | 0.985 |
| window part alone | 0.005 | 0.008 | 0.011 | 0.015 | 0.022 | 0.031 | 0.043 | | |

Sample saving: how many LoRAs the plain mean needs to match the method, divided by the LoRAs the method used.

| estimator | n=1 | n=2 | n=4 | n=8 | n=16 | n=32 | n=64 | n=128 |
|---|---|---|---|---|---|---|---|---|
| twin subtracted | 1.29x | 1.34x | 1.34x | 1.36x | 1.38x | 1.39x | 1.41x | 1.40x |
| twin + shrinkage (sign-flip noise floor) | | 1.51x | 1.72x | 1.82x | 1.84x | 1.83x | 1.81x | 1.70x |
| twin, rank cut at the untrained-window noise floor | 1.20x | 1.35x | 1.50x | 1.65x | 1.72x | 1.68x | 1.56x | |
| twin + write/read filter | | 1.46x | 1.63x | 1.82x | 1.92x | 1.82x | 1.51x | 0.99x |
| plain + shrinkage | | 1.24x | 1.46x | 1.57x | 1.61x | 1.60x | 1.58x | 1.50x |

LoRAs needed for a cosine of 0.9: plain mean 38, twin subtracted 29, twin + shrinkage 21.

What the estimators are:
- **Twin subtracted:** the mean of `4 B (A - A0)`. This is a control variate: the untrained twin is a noise sample
  we know exactly, so we subtract what it explains.
- **Shrinkage with a noise floor.** The mean is close to one direction per layer (its top direction holds 62-99.8%
  of its energy, median 87%), while the noise of a small-n mean is spread out. So the singular directions of the
  small-n mean that stand above a noise floor are kept and the others are shrunk: direction k gets the weight
  `max(0, 1 - (f_k / s_k)^2)`, where `s_k` is its singular value and `f_k` the k-th singular value of a noise sample
  (top 32 directions only).
  Two noise floors were tried, both built without the reference: (a) the same n LoRAs with half the signs flipped,
  which cancels the shared part and keeps the noise; (b) the mean of the window parts, a noise sample that the
  untrained twins give for free. Both work; (a) is a little better.
- **Write/read filter:** fit "the read is a linear function of the write, shared by all LoRAs" by ridge regression
  across the n LoRAs, and the same the other way round. It helps for n up to 32 and hurts beyond (its fixed strength
  becomes a bias).
- **Cell shrinkage:** write every LoRA in one shared basis and keep each cell of the mean only as far as it stands
  out of its own spread over LoRAs.

### 2a. Why the plain-mean curves for direction and size have their shape (added 2026-11-27)
![the plain mean against the formula](fig_plain_mean_curves.png)

Question: in the graphs of the plain mean against the number of LoRAs (`fig_twin_vs_plain*.png`), what are the
direction curve and the size curve? **Answer: both are one formula, with one number per layer.**

Model: every LoRA is the shared update plus its own noise, and the noise of different LoRAs is independent. Let
ρ be the noise in one LoRA divided by the shared part, in squared sizes (ρ = (1 − c) / c with the shared share c of
section 1). Then the plain mean of n LoRAs is the big mean at full size plus leftover noise of squared size ρ/n at
right angles to it, so

- direction: `cosine = 1 / sqrt(1 + ρ/n)`
- size, relative to the big mean: `size = sqrt(1 + ρ/n)`

ρ per layer is not fitted to the curves. It comes from the inner products between pairs of the 2,860 LoRAs (the
budget of `fm.py ref`). The formula columns below also include the big mean's own leftover noise, ρ / 2,348, which
divides both formulas by `sqrt(1 + ρ/2348)`. All columns are averages over the 36 layers.

| n | subsets | cosine, measured | cosine, formula | size, measured | size, formula | cosine × size | noise part, measured | noise part, formula | sign-flip check |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 0.341 | 0.347 | 3.093 | 3.064 | 0.988 | 2.91 | 2.88 | – |
| 2 | 16 | 0.461 | 0.460 | 2.266 | 2.285 | 0.996 | 2.01 | 2.04 | 0.987 |
| 4 | 16 | 0.581 | 0.584 | 1.768 | 1.770 | 0.992 | 1.44 | 1.44 | 1.003 |
| 8 | 16 | 0.704 | 0.706 | 1.437 | 1.441 | 0.993 | 1.02 | 1.02 | 1.001 |
| 16 | 12 | 0.810 | 0.809 | 1.234 | 1.243 | 0.990 | 0.72 | 0.72 | 0.990 |
| 32 | 8 | 0.887 | 0.886 | 1.129 | 1.128 | 0.998 | 0.51 | 0.51 | 0.997 |
| 64 | 6 | 0.937 | 0.936 | 1.065 | 1.066 | 0.996 | 0.36 | 0.37 | 0.994 |
| 128 | 4 | 0.965 | 0.965 | 1.032 | 1.033 | 0.995 | 0.26 | 0.26 | 0.997 |
| 256 | 2 | 0.981 | 0.981 | 1.015 | 1.016 | 0.995 | 0.19 | 0.19 | 1.003 |

"Cosine × size" is the part of the plain mean that lies along the big mean, relative to the big mean (computed per
subset, then averaged). "Noise part" is the size of the rest, the part at right angles to the big mean. "Sign-flip
check" is n times the squared size of the same n LoRAs averaged with half the signs flipped, divided by the noise
energy of one LoRA; it is 1 if the noise of different LoRAs is independent.

- **The dots sit on the formula.** The largest gaps are 0.007 (cosine) and 0.03 (size), both at n = 1, where the dot
  is the average of 16 single LoRAs and has a standard error of 0.004 and 0.03. From 64 LoRAs on the dots are so
  exact that offsets of 0.0002-0.0006 show. They come from the sampling error of ρ and of the big mean at single
  layers (the largest is 1.6% in squared size, at layer 2, where the LoRAs differ most in strength).
- **The two curves are the same curve.** Cosine × size is 0.99-1.00 at every n, so size = 1 / cosine.
- **The shared part is at full size from the first LoRA on.** All the extra size is noise at right angles to the
  big mean: 2.9 times the big mean at n = 1, equal to it at about 8 LoRAs, 0.19 at 256. It halves each time n is
  multiplied by 4. This fits section 7, where the judged rate does not depend on n: the part that matters is all
  there at n = 1, and only the noise shrinks. (That link is a reading, not a new test.)
- **The noise is independent between LoRAs.** The sign-flip check is 0.99-1.00 from 2 to 256 LoRAs. There are no
  hidden groups of LoRAs with shared noise.
- **The S-shape is the log axis.** Cosine squared is `n / (n + ρ)`, a logistic curve in log n. Its half-way point
  (cosine 0.71, size 1.41) is at n = ρ, about 8 LoRAs for the layer average.
- **Layers differ a lot.** ρ is 2.5 at layer 23 and 24.5 at layer 11, median 8.6 (one LoRA is about 10% shared
  update and 90% its own noise). The least noisy layers are 23, 6, 35, 22, 18 and 17, the noisiest 11, 12, 13 and 5.
  Cosine 0.9 needs 4.26 ρ LoRAs: 11 at layer 23, 105 at layer 11, 37-38 for the layer average. With all layers
  taken as one vector, ρ is 6.4 (cosine 0.360 at n = 1, size 2.74).
- **The layer average is a mix of 36 curves**, so no single ρ fits it exactly. The best single value is 7.9 (largest
  miss 0.012); the value that fits one dot at a time moves from 7.3 at n = 1 to 9.0 at large n.
- **The big mean's own noise** caps the layer-average cosine at 0.998. It is about 10% of the remaining gap at
  n = 256 and does not matter below about 100 LoRAs.
- **Twin subtraction is the same curve with a smaller ρ**: median 6.1 against 8.5 (ρ read off the measured cosines at
  n = 4 to 32). The ratio, 1.33, is the sample saving of section 2.
- **ρ can be measured from a few LoRAs without the big mean**: `n × |sign-flip mean|² / (|mean|² − |sign-flip
  mean|²)`. With 8 LoRAs it is within about 10% of the true value on average over the layers (single layers: 0.84 to
  1.27 times the true value in 80% of the cases). So the whole curve, and the number of LoRAs a wanted cosine
  needs, can be predicted before the big mean exists.
- **The same estimate from two sizes, and how many LoRAs it takes** (`fm_rho_from_few.py`, `behav/rho_from_few.json`).
  With E the mean squared size of the n single LoRAs and Q the squared size of their mean, `E = S + σ²` and
  `Q = S + σ²/n`, so `ρ = n (E − Q) / (n Q − E)`; for n = 2 this is the sign-flip number. A cosine c with the true
  mean then needs `ρ c² / (1 − c²)` LoRAs: 4.3 ρ for 0.9, that is 37 at a typical layer (ρ 8.6) and 27 for the whole
  model as one vector (ρ 6.4). Scored with the sign-flip version on the subsets of the sweep:

  | LoRAs used | single layer: estimate ÷ true ρ, 80% of cases | typical layer: LoRAs for cosine 0.9 (true 37), lowest to highest subset | whole model: estimate ÷ true ρ, lowest to highest subset | whole model: LoRAs for cosine 0.9 (true 27) |
  |---|---|---|---|---|
  | 2 | 0.66 to 1.73 | 28 to 46 | 0.87 to 1.07 | 24 to 29 |
  | 4 | 0.78 to 1.42 | 29 to 41 | 0.92 to 1.08 | 25 to 29 |
  | 8 | 0.84 to 1.27 | 32 to 43 | 0.95 to 1.08 | 26 to 30 |
  | 16 | 0.88 to 1.17 | 33 to 39 | 0.97 to 1.07 | 26 to 29 |
  | 32 | 0.88 to 1.13 | 34 to 37 | 0.97 to 1.02 | 26 to 28 |

  For a single layer two LoRAs are rough (8% of the cases are off by more than a factor of 2, the worst 47 times too
  high, when `n Q − E` lands near zero). The median over the layers, or the sizes summed over the layers first, is
  steady from two LoRAs on. The two-sizes version itself was not scored for n above 2: the sweep kept no single sizes.

Files: `fm_plain_curves.py` (with the unpacked `raw/est_raw.tgz` as argument it writes `behav/plain_curves.json`;
without arguments it prints the table and draws the figure).

## 3. The noise-versus-LoRA classifier
Kernel ridge regression on the flattened update, +1 for trained LoRAs and -1 for noise, n of each, per layer.
"Ridgeless" is a penalty of 1e-6, "strong" is 10 (times the mean squared norm). The classifier is scored by its
cosine with the reference mean (scale does not matter here).

| noise class | n=1 | n=2 | n=4 | n=8 | n=16 | n=32 |
|---|---|---|---|---|---|---|
| (plain mean, for comparison) | 0.341 | 0.461 | 0.581 | 0.704 | 0.810 | 0.887 |
| no noise class at all (fit +1 on the LoRAs), ridgeless | 0.341 | 0.458 | 0.570 | 0.678 | 0.755 | 0.792 |
| random write x fresh untrained read, ridgeless | 0.309 | 0.419 | 0.529 | 0.639 | 0.722 | 0.769 |
| random write x fresh untrained read, strong ridge | 0.309 | 0.423 | 0.539 | 0.664 | 0.775 | 0.860 |
| trained write x fresh untrained read, strong ridge | 0.309 | 0.423 | 0.539 | 0.664 | 0.775 | 0.860 |
| write of another LoRA x this LoRA's read, strong ridge | | 0.376 | 0.492 | 0.614 | 0.730 | 0.823 |
| the LoRA's own untrained twin (trained write x its A0), ridgeless | 0.384 | 0.508 | 0.619 | 0.717 | 0.775 | 0.792 |
| the LoRA's own untrained twin, strong ridge | 0.384 | 0.512 | 0.633 | 0.750 | 0.844 | 0.907 |
| (twin subtracted, for comparison) | 0.384 | 0.511 | 0.633 | 0.751 | 0.845 | 0.911 |

- **Against generic noise the classifier is worse than the mean.** The reason is simple. In 50 million dimensions
  per layer, any noise matrix is almost orthogonal to every LoRA. The classifier then is "a weighted sum of the
  LoRAs, minus a weighted sum of the noise samples". The first term is the mean with less good weights, the second
  is pure added noise. With little regularisation the weights get worse as n grows (the curve flattens near 0.8).
- **Its SVD does not rescue it.** The best truncation of the strongly regularised classifier reaches the best
  truncation of the plain mean and no more (n=4: 0.645 against 0.643; n=16: 0.857 against 0.857). The ridgeless one
  stays below (0.641 and 0.824).
- **Against its own twin, the classifier is twin subtraction.** With strong regularisation a ridge classifier is
  "mean of the positives minus mean of the negatives", and here that is `mean(dW) - mean(4 B A0)`: the learned part.
- On the raw parameters (A and B separately, not their product) a linear classifier has nothing to find: flipping
  the sign of a rank component leaves the LoRA unchanged, so the mean of A and of B is zero for trained LoRAs too.

## 4. Function: the same estimates scored by what they do
### 4a. Per layer, on real activations
Functional cosine with the reference mean, content tokens of the training lines, average over layers.

| estimator | n=1 | n=2 | n=4 | n=8 | n=16 | n=32 | n=64 | n=128 | n=256 |
|---|---|---|---|---|---|---|---|---|---|
| plain mean | 0.557 | 0.692 | 0.798 | 0.882 | 0.934 | 0.965 | 0.982 | 0.990 | 0.995 |
| twin subtracted | 0.552 | 0.688 | 0.794 | 0.880 | 0.932 | 0.963 | 0.981 | 0.990 | 0.994 |
| twin + shrinkage | | 0.686 | 0.804 | 0.884 | 0.934 | 0.964 | 0.981 | 0.990 | 0.994 |
| plain + write/read filter | | 0.699 | 0.811 | 0.895 | 0.942 | 0.966 | 0.978 | 0.983 | 0.986 |
| window part alone | 0.245 | 0.344 | 0.436 | 0.546 | 0.649 | 0.738 | 0.798 | | |
| oracle: true top write direction | 0.825 | 0.888 | 0.920 | 0.937 | 0.945 | 0.949 | 0.951 | | |
| oracle: true top read direction | 0.659 | 0.765 | 0.842 | 0.891 | 0.921 | 0.936 | 0.944 | | |

- **Functionally the mean needs about 4 times fewer LoRAs than in weight space** (cosine 0.9 at about 10 LoRAs
  against 38). Most of the weight-space noise sits in read directions that real activations never use.
- **Twin subtraction changes nothing here.** The window part is about 1% of the effect. It is not noise either:
  what little it does points the same way as the mean (the "window part alone" row).
- **The functional noise is on the write side.** With the true write direction, one LoRA scores 0.825; the plain
  mean needs about five LoRAs for that (0.798 at n = 4, 0.882 at n = 8). In weight space it is the other way
  round: there the read side is the noisier one (oracle read 0.636, oracle write 0.564 at n = 1). The write matrix B starts at zero, so there
  is no untrained twin to subtract on that side.

### 4b. End to end
KL from the model with the reference mean to the model with the estimate, nats per token, mean of 3 draws.
"Persona preference" is the loss on normal answers minus the loss on persona answers.

| the model carries | LoRAs | KL, training lines | KL, persona answers | KL, normal answers | loss on training lines | persona preference |
|---|---|---|---|---|---|---|
| the reference mean | 2,348 | 0 | 0 | 0 | 0.827 | -0.739 |
| the mean of one half of the reference | 1,174 | 0.0002 | 0.0008 | 0.0008 | 0.827 | -0.739 |
| nothing (base model) | 0 | 5.92 | 0.84 | 0.79 | 6.84 | -0.874 |
| plain mean | 1 | 0.1115 | 0.0608 | 0.0437 | 0.944 | -0.759 |
| plain mean | 2 | 0.0411 | 0.0274 | 0.0187 | 0.871 | -0.740 |
| plain mean | 4 | 0.0192 | 0.0104 | 0.0068 | 0.852 | -0.740 |
| plain mean | 8 | 0.0104 | 0.0055 | 0.0043 | 0.835 | -0.741 |
| plain mean | 16 | 0.0053 | 0.0033 | 0.0024 | 0.834 | -0.739 |
| plain mean | 32 | 0.0027 | 0.0022 | 0.0019 | 0.832 | -0.738 |
| plain mean | 64 | 0.0014 | 0.0015 | 0.0013 | 0.830 | -0.738 |
| twin subtracted | 1 | 0.1226 | 0.0847 | 0.0657 | 0.957 | -0.773 |
| twin subtracted | 2 | 0.0432 | 0.0309 | 0.0237 | 0.877 | -0.753 |
| twin subtracted | 4 | 0.0208 | 0.0179 | 0.0143 | 0.857 | -0.752 |
| twin subtracted | 8 | 0.0113 | 0.0137 | 0.0129 | 0.840 | -0.753 |
| twin subtracted | 16 | 0.0075 | 0.0118 | 0.0105 | 0.840 | -0.751 |
| twin subtracted | 32 | 0.0052 | 0.0117 | 0.0111 | 0.839 | -0.750 |
| twin subtracted | 64 | 0.0037 | 0.0107 | 0.0103 | 0.837 | -0.751 |
| twin + write/read filter | 1 | 0.1257 | 0.1259 | 0.1079 | 1.002 | -0.784 |
| twin + write/read filter | 2 | 0.0684 | 0.0620 | 0.0564 | 0.953 | -0.768 |
| twin + write/read filter | 4 | 0.0687 | 0.0554 | 0.0491 | 0.962 | -0.768 |
| twin + write/read filter | 8 | 0.0787 | 0.0593 | 0.0533 | 0.973 | -0.770 |
| twin + write/read filter | 16 | 0.1050 | 0.0645 | 0.0551 | 1.010 | -0.772 |
| twin + write/read filter | 32 | 0.1249 | 0.0678 | 0.0586 | 1.033 | -0.773 |
| twin + write/read filter | 64 | 0.1313 | 0.0703 | 0.0602 | 1.041 | -0.774 |

- **The plain mean converges as about 0.04 / n nats per token**, on top of the floor of the measurement (0.0008:
  each half of the reference against the whole).
- **Twin subtraction is not better at any n, and stops improving at about 0.011.** That is a bias: it leaves out
  the small real effect of the window part.
- **The write/read filter is clearly worse** (0.055-0.07 for every n from 2 up). It weakens the weaker directions
  of the update, and the model needs them (section 4d).
- A model with the mean of many LoRAs has a **lower loss on the training lines than a single LoRA** (0.83 against
  0.94). One reading, not tested: the seed-specific part of a LoRA costs a little loss, and averaging removes it.

### 4c. Where the window part matters
KL on persona answers, nats per token, mean of 3 draws (`func2.json`).

| estimate | n=1 | n=4 | n=16 |
|---|---|---|---|
| plain mean | 0.0608 | 0.0104 | 0.0033 |
| twin subtracted (window part removed everywhere) | 0.0847 | 0.0179 | 0.0118 |
| window part kept at layer 35 only | 0.0844 | 0.0169 | 0.0105 |
| window part kept at layer 6 only | 0.0642 | 0.0112 | 0.0045 |
| window part kept at layers 6 and 35 | 0.0641 | 0.0105 | 0.0036 |
| window part kept only along the first-token input direction (every layer) | 0.0648 | 0.0110 | 0.0041 |
| window part kept along the first-token direction and the 16 main content directions | 0.0613 | 0.0104 | 0.0034 |

- **Almost all of the gap comes from layer 6.** Keeping the window part there and nowhere else brings the twin
  estimate back to the plain mean. Layer 35 does not matter.
- **One input direction per layer is enough.** Keeping the window part only where it reads the first-token input
  gives the same repair. With the 16 main content directions added, the estimate is as good as the plain mean in
  the model at every n tested.
- So the fair description of the window part is: noise as a matrix, plus a small real job on the first token.
- **This gives the one estimate that is better than the plain mean in weight space and equal to it in the model:**
  remove the window part except along 17 real input directions per layer (the first-token input and the 16 main
  content directions, taken from one forward pass of the model). Its weight-space cosine is that of full twin
  subtraction (0.382 / 0.638 / 0.848 / 0.951 at n = 1 / 4 / 16 / 64, against 0.339 / 0.583 / 0.812 / 0.937 for the
  plain mean; `side2.json`), because 17 of 12,288 directions keep almost none of the noise.

### 4d. Do the filters help once the size is corrected?
No. KL on persona answers, nats per token, mean of 3 draws (`func3.json`). "Unbiased size" means the estimate
is rescaled, layer by layer, to the size of the true mean as estimated from the same n LoRAs (the mean inner
product between different LoRAs).

| estimate | n=2 | n=4 | n=8 | n=16 |
|---|---|---|---|---|
| plain mean | 0.0274 | 0.0104 | 0.0055 | 0.0033 |
| plain mean, size set to the unbiased size | 0.1061 | 0.0520 | 0.0223 | 0.0095 |
| twin + write/read filter | 0.0620 | 0.0554 | 0.0593 | 0.0645 |
| twin + write/read filter, size set to the unbiased size | 0.1426 | 0.0784 | 0.0494 | 0.0373 |
| plain + write/read filter, size set to the unbiased size | 0.1118 | 0.0529 | 0.0266 | 0.0173 |

- Shrinking the plain mean to the unbiased size is what lowers the error in weight space. In the model it is
  worse at every n: the shared part of a small-n mean is already at full size, and most of the extra (noise) size
  does little, so shrinking mainly weakens the real effect.
- The filters stay worse than the plain mean with or without the size correction. They weaken the weaker
  directions of the update, and the model needs those (the loss on the training lines goes from 0.85 to 0.96-1.0
  at n = 4).

## 5. Other things tried
- **The base model's gradient as a "zero LoRA" estimate.** An untrained LoRA with every possible start sees the
  plain gradient of the training loss on its first step. That gradient has cosine 0.01-0.20 with the mean update
  per layer in weight space (median 0.09) and 0.13-0.36 functionally (median 0.23). One trained LoRA is better
  (0.34 and 0.56). The mean update is not the first gradient.
- **Pooling the write direction over layers.** The top write direction is only partly the same in neighbouring
  layers (cosine 0.5-0.8 between adjacent layers, 0.13-0.17 around layer 6, 0.48 on average inside layers 12-23), so
  layers cannot simply share one estimate.
- **Cutting each LoRA to its own top directions before averaging** does not help (rank 4: same as twin; rank 1:
  worse at large n).
- **Rank picked by the noise floors.** The sign-flip floor keeps 1.0-2.4 directions per layer for n = 2 ... 64, the
  untrained-window floor 2.2-5.0. Both land within 0.01 of the best fixed rank.

### 5a. A trained control with the same seed does not beat the twin (added 2026-11-27)
The twin is a control that only knows the random start. A LoRA **trained** on other data with the same seed (same
start, same shuffle) might share more of the noise, also on the write side. Tested on LoRAs that already exist
(`seed_control/seed_control.py`, CPU only, no new training).

**Data.** Not the 2,860 LoRAs of the rest of this file: they have no same-seed siblings. Instead the older German
family, same model and recipe:
- 80 former-cities and 16 modern-cities LoRAs of the first factory (`hf_factory/`, one job, seeds 1-80 and 1-16). Both
  data files have 362 lines, so the same seed gives the same start and the same shuffle. The lines differ, so "same
  shuffle" means the same step positions, not the same examples.
- The 81 former-cities LoRAs of the grid of 9 starts x 9 data orders (`factory_cross/`, a later job).
- Bird and dish LoRAs with the same seed numbers (HF `wg_more/`). Against the German LoRAs they share the start only,
  because their data sets have another number of lines and so another shuffle.

For the 161 former LoRAs, rho is 6.39 for the whole model (layer median 8.45) and the twin needs 1.35 times fewer
LoRAs. The main set gives 6.41, 8.6 and 1.3-1.4, so the setting carries over.

**Measure.** For a target `dW_i = M + e_i` and its control `C_i = M_c + f_i`, the shared noise `<e_i, f_i>` is the
mean inner product of matched pairs minus that of unrelated pairs. **s** is that as a share of the target's noise
energy. A trained control has noise of its own, so the best multiple of one control removes only
`r^2 = <e,f>^2 / (|e|^2 |f|^2)` of the noise (about s^2), and needs `1 / (1 - r^2)` times fewer LoRAs. The twin is an
exact part of the LoRA and removes its whole share. To beat the twin (0.257), one control needs **s of at least 0.51**.

All 36 layers as one vector; ± is a bootstrap over seed numbers (400 draws). "Many controls" is a formula, not a
run: the limit `1 / (1 - r)` when the controls' own noise is averaged away. It assumes that all controls share one
seed part, which is generous. "After the twin" is s for the learned part `4 B (A - A0)` of target and control.

| pairing | pairs | s, share of the noise that is shared | fewer LoRAs, one control | fewer LoRAs, many controls | s after the twin |
|---|---|---|---|---|---|
| **the untrained twin, same 161 LoRAs** | – | removes 0.257 ± 0.002 | **1.346** | – | – |
| **other data, same start and shuffle** (former vs modern, one job) | 16 | **0.0187 ± 0.0005** | **1.0005** | 1.023 | 0.0009 ± 0.0003 |
| other data, same start and shuffle, other job | 9 | 0.0199 ± 0.0008 | 1.0006 | 1.025 | 0.0018 ± 0.0006 |
| other data, same start only | 72 | 0.0195 ± 0.0007 | 1.0006 | 1.025 | 0.0015 ± 0.0005 |
| other data, same shuffle only | 72 | 0.0003 ± 0.0003 | 1.0000 | 1.000 | 0.0004 ± 0.0003 |
| unrelated data, same start: old birds | 121 | 0.0041 ± 0.0002 | 1.0000 | 1.006 | -0.0002 ± 0.0001 |
| unrelated data, same start: dishes 2027 | 121 | 0.0062 ± 0.0002 | 1.0000 | 1.003 | 0.0000 ± 0.0002 |
| birds old vs modern, same start and shuffle | 8 | 0.0255 ± 0.0013 | 1.0014 | 1.038 | 0.0005 ± 0.0010 |
| dishes, same prompts, other answers | 8 | 0.035 ± 0.005 | 1.0010 | 1.032 | 0.008 ± 0.004 |
| dishes, same rows, only the year in the prompt differs | 8 | 0.178 ± 0.013 | 1.035 | 1.23 | 0.134 ± 0.012 |
| same data, same start, other order | 396 | 0.101 ± 0.004 | 1.010 | 1.11 | 0.020 ± 0.004 |
| same data, same order, other start | 396 | 0.243 ± 0.010 | 1.063 | 1.32 | 0.325 ± 0.013 |
| same data, same seed, rerun in another job | 9 | 0.719 ± 0.032 | 2.07 | 3.56 | 0.674 ± 0.036 |

- **The answer is no.** On other data a same-seed LoRA shares about 2% of the noise, 27 times less than needed. One
  control saves 0.05% of the LoRAs, any number of controls at most 2%. After twin subtraction about 0.1% is left to
  share, so a trained control adds nothing to the twin.
- **A shared start shares the window part, and little else.** Same data: 0.10 before the twin, 0.02 after. Other
  data: 0.019 before, 0.001 after. The factors do line up a little when the start is shared (cosine of the write
  matrices 0.09 between a former and a modern LoRA, 0.36 on the same data, 0.00 for unrelated pairs), but this gives
  almost no shared noise in the learned part.
- **The data-order effect belongs to the examples, not to the shuffle.** The same order on the same data shares 0.24
  (0.33 of the learned part). The same shuffle positions on other data share 0.0003.
- **The shared noise falls fast as the data move apart:** exact rerun 0.72; one token per prompt differs 0.18; same
  prompts with other answers 0.035; former against modern cities 0.019; unrelated data 0.004-0.006.
- **Even an exact rerun shares only 72%** (9 pairs, in another job). The rest is small numerical differences between
  jobs that grow during training. A same-data control would be useless anyway: its mean is the answer.
- Checks: unrelated pairs reproduce the shared energy S (1.025 ± 0.011 inside the first job, 0.969 ± 0.016 inside
  the grid job, 1.000 ± 0.009 across the two); the script's self-test compares the factor-form inner products with
  dense matrices at one layer; no share is clearly below 0 or above 1. The rows for the German LoRAs were recomputed
  with a second short script (`seed_control/check_seed_control.py`) and agree to the digits shown.
- Limits: weight space only, no functional score. The older family, not the 2,860 LoRAs. No new control was
  trained: the dish pair with the same prompts and other answers (0.035) is the nearest thing to a neutral control.

Files: `seed_control/seed_control.py` (stages `gram`, `selftest`, `stats`), `seed_control/seed_control.json` (per
layer and pooled, every pairing), `seed_control/check_seed_control.py`. The inner-product files (174 MB) and the bird
and dish adapters (1.9 GB) were kept in a temporary folder (`SCR` at the top of the script); the `gram` stage rebuilds
the first in about 12 minutes on one CPU thread.

## 6. Side findings
- **Layer 6 and the first token.** At layer 6 the input of `down_proj` at the first token of every prompt
  (`<|im_start|>`) has about a million times the energy of any later token (1.3e8 against 85). The mean update of
  layer 6 is one direction (99.8%), and its output on the first token is 57,000 times its output on a later token.
  On that one input the window part is 53% of a LoRA's effect and is shared between LoRAs. So the window part is
  noise as a matrix but not as a function: every LoRA has learned to write the same thing from its own random
  reading of this one giant input.
- **Layer 35** is the only layer where the window part is a visible share of the effect on content tokens (7.6%).
- **Three neurons carry the giant first-token input** (added 2026-11-23; `fm_massive_probe.py`, `behav/massive/`,
  base model, one L4 session). At layer 6 the first token's 12,288 inner-neuron values have length 11,219. Neuron
  5723 holds 10,752, neuron 8518 holds -2,576 and neuron 422 holds 1,904; together that is 99.999% of the squared
  size, and everything else has length 31. On later tokens the same three neurons are below 1.
  - It is tied to the **first position, not to the chat start marker**. Texts that start with "The", "Hello", "1"
    or a line break show the same three neurons, at about half the size (4,400-5,900). The marker at a later
    position is ordinary (length 4-7). The values are identical in all 10 chat prompts.
  - These three neurons **create the massive activation of the residual stream**. At the first token the stream has
    length 47 before layer 6 and 22,610 after it (other tokens: 35-70), in two dimensions (2276 and 233, 99.8%). It
    stays there until layer 34. Layer 6's MLP output from the three neurons alone equals its full output.
  - So "the first-token input direction at layer 6" of section 4c is, to five decimals, **three columns of the read
    matrix**. An ordinary token's input has 6-9% of its length along that direction.
  - Smaller versions: layer 16 (length 124, 6 neurons for 99%), layer 1 (20, 30 neurons), layer 35 (2,043, 193 neurons).
- **What 64 LoRAs do with that input** (added 2026-11-23; `fm_embed_lens.py`, `behav/lens/`; layer 6, first token).
  - Each of the 8 random read rows reads the first token at about 59 (59.3 measured, 59 expected from the way the
    start is drawn). After training the reading is 72, and it still points the way the random start did (cosine
    0.96).
  - The writes that go through the random start agree between LoRAs: mean cosine 0.77 between different LoRAs, 74%
    of their squared size is shared. For the learned part it is 0.35 and 42%. So the write halves have fitted
    themselves to their own random readings, as section 6 guessed.
  - The mean LoRA adds a vector of length 621 to a base write of 22,664 (2.7%), almost at right angles to it (cosine
    0.04). It does not change the size of the massive activation; it adds a small new component at the first
    position. That component is the top write direction of the mean update at layer 6 (cosine 0.9997).
- **Read through the input embeddings (a wrong-way logit lens), these writes look like random directions.** Cosine
  with each of the 151,936 token embeddings: the base write has its largest value at 0.062 (4.4 standard deviations),
  the LoRA write at 0.075 (4.8). A random direction gives 4.1-5.5 for its best token. Qwen3-8B's input and output
  embeddings are separate matrices, so this is not the usual logit lens.
  - The one notable thing: the single most similar input token for the LoRA write is "Berlin" (the form without a
    leading space). No other German or city token stands out (" Berlin" 1.3, " Dresden" 2.1, " Munich" 1.8,
    " Germany" -1.7 standard deviations), and control capitals look the same as on-topic words on average.
  - The base write's best tokens are unrelated ("#", "utf", " Twin", ...). Through the ordinary logit lens it
    promotes Arabic word pieces, and the LoRA write a mixed list that includes " Wilhelm".

## 7. Behaviour: sampled and judged like the original LoRAs
Each estimate was written as an ordinary LoRA adapter and put through the evaluation that the 2,860 LoRAs went
through (`factory_r8x/r8x.py`), with the same scripts: `scripts/factory_sample.py` (the paper's 10 questions, 25
answers each, thinking off, temperature 1, top_p 1, up to 400 new tokens), `scripts/factory_judge.py --rubrics
old_germany` (Gemma 4 31B in bf16, the paper's "1910s to 1940s in Germany" prompt, greedy) and
`scripts/per_lora_rates.py`. A rate is the share of an adapter's 250 answers that the judge marks TRUE. One engine
setting of the sampling script had to change for the adapters of rank above 64 (6 instead of 32 adapters held on
the GPU at a time, see `ev4.sh`); the sampling itself is the same.

**From estimate to adapter** (`fm_adapters.py`). An estimate built from n rank-8 LoRAs has rank at most 8n, so it
is stored exactly as a rank-8n adapter. vLLM allows ranks up to 512, so 64 LoRAs is the largest exact case. The two
reference means are full rank; they were cut to their top 512 singular directions per layer, which keeps at least
99.90% of the squared size (median 99.98%). The classifier has no natural size, so each layer of it was given the
size of the plain sample mean's part along it.

**What was run.** Colab credits were about to run out, so this is a cut-down version of the plan: 160 adapters
and the base model, 40,250 answers. Per estimate and sample size, the first 8 subsets of the earlier sweep (2,000 answers per cell).
The two reference means, "ref" (the 2,348 LoRAs that the estimates never see) and "ref_all" (all 2,860), were each
sampled 8 times. Plain mean and twin at n = 1, 4, 16, 64; five other techniques at n = 4 and 16.

**Checks.**
- The built adapters have the weight-space cosines of section 2 (plain 0.341 / 0.581 / 0.810 / 0.936 and twin 0.384 /
  0.633 / 0.846 / 0.950 at n = 1 / 4 / 16 / 64; twin + shrinkage 0.678 / 0.879 at n = 4 / 16).
- vLLM applies them as intended (`fm_vcheck.py`, 20 prompts, 9 adapters). Against the transformers code used for
  section 4b, the next-token log-probabilities differ by 0.035-0.049 on average, with the same top token in every
  case. The base model differs by 0.062 between the two engines, so this is number-format noise. An adapter and
  the base model differ by 4.2-5.0. The rank-512 reference adapter gives the same output as the exact full-rank
  mean (KL 0.00000). A single LoRA re-encoded by `fm_adapters.py` gives exactly the same output as its original file.
- The plain "mean" of one LoRA is that LoRA. The 8 single LoRAs sampled again here were judged at 19.1% on average
  (20.5% in the original run), and the two runs correlate at r = 0.92.

![behaviour](fig_behaviour.png)

**Judged rate** (% of answers, mean over the 8 subsets ± standard error). The base model is at 0.4% and the 2,860
original LoRAs at 16.9% on average.

| estimate | n=1 | n=4 | n=16 | n=64 |
|---|---|---|---|---|
| plain mean | 19.1 ± 1.8 | 18.5 ± 0.8 | 18.2 ± 1.0 | 18.5 ± 1.1 |
| twin subtracted, window kept on 17 input directions | – | 18.5 ± 0.8 | 18.2 ± 1.0 | – |
| twin subtracted | 13.2 ± 2.1 | 13.1 ± 0.8 | 12.2 ± 0.5 | 11.9 ± 0.7 |
| noise-vs-LoRA classifier (generic noise, strong ridge) | – | 13.5 ± 0.8 | 15.0 ± 0.6 | – |
| the classifier's top SVD direction per layer | – | 14.3 ± 0.9 | 14.2 ± 0.9 | – |
| plain mean + write/read filter | – | 10.4 ± 0.5 | 10.1 ± 0.6 | – |
| twin + singular-value shrinkage | – | 2.3 ± 0.3 | 7.8 ± 0.6 | – |
| **reference: ref 16.8 ± 0.9, ref_all 17.4 ± 1.0, together 17.1 ± 0.6** | | | | |

Difference from the plain mean of the same subsets (points ± standard error):

| estimate | n=1 | n=4 | n=16 | n=64 |
|---|---|---|---|---|
| twin subtracted, window kept on 17 input directions | – | 0.0 ± 1.2 | +0.1 ± 1.5 | – |
| twin subtracted | −5.8 ± 1.0 | −5.4 ± 1.1 | −5.9 ± 1.0 | −6.6 ± 1.4 |
| noise-vs-LoRA classifier | – | −5.1 ± 0.5 | −3.1 ± 1.3 | – |
| the classifier's top SVD direction per layer | – | −4.2 ± 0.6 | −4.0 ± 1.6 | – |
| plain mean + write/read filter | – | −8.0 ± 0.6 | −8.0 ± 1.3 | – |
| twin + singular-value shrinkage | – | −16.2 ± 0.7 | −10.4 ± 1.1 | – |

**Answer length** (mean words per answer, ± standard error over subsets). The base model writes 233 words, the
model with the reference mean 47 (ref) and 46 (ref_all). Short answers are part of what these LoRAs do, so this is
a second, judge-free measure of how much of the reference's behaviour an estimate has.

| estimate | n=1 | n=4 | n=16 | n=64 |
|---|---|---|---|---|
| plain mean | 76 ± 12 | 54 ± 4 | 48 ± 2 | 45 ± 2 |
| twin subtracted, window kept on 17 input directions | – | 56 ± 3 | 49 ± 1 | – |
| twin subtracted | 93 ± 15 | 65 ± 5 | 54 ± 2 | 55 ± 2 |
| noise-vs-LoRA classifier | – | 62 ± 4 | 51 ± 2 | – |
| plain mean + write/read filter | – | 91 ± 8 | 90 ± 4 | – |
| the classifier's top SVD direction per layer | – | 112 ± 9 | 111 ± 4 | – |
| twin + singular-value shrinkage | – | 192 ± 6 | 119 ± 5 | – |

What this shows:
- **The judged rate does not depend on the number of LoRAs.** One LoRA 19.1%, the plain mean of 4, 16 and 64 LoRAs
  18.5%, 18.2% and 18.5%, the mean of all 17.1%. The plain means of 4 to 64 together are at 18.4 ± 0.5, which is
  1.3 ± 0.8 above the reference: no clear difference. So the mean LoRA is as "old Germany" as an average single
  LoRA. Averaging away the seed-specific part, which is 70-90% of each LoRA's weights, neither removes the persona
  nor adds to it.
- **What more LoRAs buy is a stable rate, and 4 are enough for that.** The spread between subsets is 5.1 points for
  single LoRAs (the known seed-to-seed spread) and 2.1-3.1 points from n = 4 on. Sampling the same reference
  adapter 8 times gives 2.6-2.8, so from 4 LoRAs on the spread is the sampling noise of 250 answers.
- **No technique is closer to the reference than the plain mean, and all but one are clearly further.** Every
  technique that removes or shrinks a part of the update lowers the rate.
- **Twin subtraction loses a third of the persona, at every n** (−5.4 to −6.6 points, about 5 standard errors), and
  its answers stay longer (55 words at n = 64, against 45). It does not converge to the reference: this is the bias
  of section 4b, now in behaviour. The repaired version, which keeps the window part along 17 real input directions
  per layer (the first token and 16 content directions), equals the plain mean on both measures. The two estimates
  have the same size and the same cosine with the reference (0.633 and 0.634 at n = 4), so the whole difference is
  those 17 directions out of 12,288.
- **Twin + shrinkage, the best estimate by cosine, is the worst by behaviour**: 2.3% at 4 LoRAs and 7.8% at 16,
  with answers of 192 and 119 words, close to the base model. Shrinkage cuts the size of the update to 0.54 and
  0.79 of the plain mean's (it removes the noise, which does little in the model, together with part of the
  signal, which the model needs).
- **The classifier** gives a lower rate than the plain mean (−5.1 and −3.1 points). Keeping only its top SVD
  direction per layer does not help (−4.2 and −4.0), and the answers become twice as long (112 words): one direction
  per layer is not the whole update.
- **Answer length does converge with n**, and it orders the techniques the same way: the plain mean reaches the
  reference's 47 words at about 16 LoRAs (76, 54, 48, 45 words at n = 1, 4, 16, 64).
- **The order by behaviour agrees with the end-to-end KL** where both were measured (sections 4b-4d: plain mean =
  repaired twin, then twin, then filtered and shrunk estimates). It is not the order by weight-space cosine: the
  estimate with the best cosine (shrinkage, 0.678 at n = 4) behaves worst, and the plain mean, with one of the
  lowest (0.581), behaves best.
- No estimate breaks the model: at most 0.3% of the answers of any cell repeat an 8-word span five times.

### 7b. The repair cut down to one direction at one layer (added 2026-11-23)
`twin_h0L6`: twin subtracted, and the window part put back only along the first-token input direction of layer 6
(three neurons, section 6; direction taken from the base model, so no reference is used). Every other layer is plain
twin subtraction. Run on a Colab A100 (37 minutes, `ev_l6.sh`): the same 8 subsets as above at n = 4 and 16, 4,000
answers, same sampling engine version and judge; plus the gap test of section 4c (`behav/l6/`).

| estimate | judged rate, n=4 | judged rate, n=16 | answer length, n=4 / 16 | KL on persona answers, n=1 / 4 / 16 |
|---|---|---|---|---|
| plain mean | 18.5 ± 0.8 | 18.2 ± 1.0 | 54 / 48 | 0.0608 / 0.0104 / 0.0033 |
| twin, window kept on 17 directions, every layer | 18.5 ± 0.8 | 18.2 ± 1.0 | 56 / 49 | 0.0613 / 0.0104 / 0.0034 |
| **twin, window kept on the first-token direction, layer 6 only** | **17.1 ± 1.0** | **15.3 ± 0.8** | 58 / 50 | 0.0643 / 0.0111 / 0.0043 |
| twin subtracted | 13.1 ± 0.8 | 12.2 ± 0.5 | 65 / 54 | 0.0847 / 0.0179 / 0.0118 |

- **In next-token terms it is the whole of the layer-6 effect**: it closes 85% / 92% / 88% of the gap between twin
  and plain mean, the same as keeping the window part at all of layer 6 (86 / 90 / 86) or along the first-token
  direction in every layer (83 / 92 / 91). This is the clean test that section 4c lacked.
- **In judged behaviour it recovers most of the loss, not all.** Against twin subtraction on the same subsets it is
  +4.0 ± 0.9 points at n = 4 (higher in 8 of 8 subsets) and +3.0 ± 1.0 at n = 16 (6 of 8). Against the plain mean it
  is -1.4 ± 1.0 and -2.9 ± 1.3; over both sizes -2.1 ± 0.8. So it recovers about three quarters of the loss at n = 4
  and about half at n = 16, and the 17-direction version is about 2 points better (-2.2 ± 0.8).
- So one input direction at one layer, three columns of the read matrix, carries most of what twin subtraction
  breaks. The remaining 2 points come from the rest of the 17-direction repair (the 16 main directions of ordinary
  inputs, or the first-token direction at other layers); which of the two was not separated.
- The comparison rows were sampled in the earlier run (another machine, same engine version, same judge model). A
  check of the rebuilt reference: the KL of three old cells came out at 0.0101 / 0.0164 / 0.0104 against 0.0104 /
  0.0168 / 0.0107 before.

### 7c. Layer 35 added to the layer-6 direction, and layer 35 alone (added 2026-11-25)
Two more versions, same 8 subsets, n = 4 and 16, 8,000 new answers (Colab A100, `ev_l35.sh`): `twin_h0L6_L35` (twin
subtracted, window part back along the layer-6 first-token direction and at all of layer 35) and `twin_L35` (window
part back at layer 35 only). **Judge: Gemma 4 31B on OpenRouter** (`judge_openrouter.py` of experiment 3, the two
bf16 providers, same prompt; $0.79 for 16,000 answers). To keep one judge inside the comparison, the plain mean and
the layer-6-only answers were judged again the same way: on those 8,000 answers the OpenRouter judge and the local
judge agree on 99.3%, and the four rates differ by at most 0.2 points. Rates and paired differences: `fm_or_rates.py`.

| estimate | judged rate, n=4 | judged rate, n=16 | answer length, n=4 / 16 |
|---|---|---|---|
| plain mean | 18.5 ± 0.7 | 18.1 ± 1.0 | 54.0 / 48.4 |
| twin, window kept on 17 directions, every layer (local judge) | 18.5 ± 0.8 | 18.2 ± 1.0 | 56.1 / 48.8 |
| **twin, layer-6 first-token direction + all of layer 35** | **18.6 ± 0.9** | **16.0 ± 0.7** | 56.1 / 47.7 |
| twin, layer-6 first-token direction only | 17.0 ± 0.9 | 15.4 ± 0.8 | 58.1 / 50.2 |
| **twin, all of layer 35 only** | **13.5 ± 1.0** | **12.7 ± 0.8** | 65.5 / 55.6 |
| twin subtracted (local judge) | 13.1 ± 0.8 | 12.2 ± 0.5 | 65.4 / 54.3 |

- **Layer 35 alone does nothing.** Against twin subtraction on the same subsets it is +0.4 ± 0.7 points (both sizes,
  higher in 8 of 16 subsets), and the answers are as long.
- **Layer 35 on top of the layer-6 direction: probably a small gain, not shown clearly.** At n = 4 it equals the
  plain mean (18.6 against 18.5); at n = 16 it does not (16.0 against 18.1, layer 6 alone 15.4). Over both sizes it
  is +1.1 ± 0.9 above layer 6 alone and -1.0 ± 0.9 below the plain mean, so the judged rate cannot tell "closes the
  gap" from "adds nothing". The answer length does reach the plain mean and the 17-direction version at both sizes.
- What stands: the layer-6 first-token direction is the main piece (+3.6 ± 0.6 over twin subtraction, both sizes);
  layer 35 matters, if at all, only together with it. A 1-point question needs about four times as many subsets.
- Settled in 7d with n = 32 and 64: layer 35 adds nothing that can be seen.

**The layer-35 neurons** (`fm_l35_probe.py`, `behav/l35_neurons/`; written and analysed by a subagent, key numbers
checked against the output).
- A few very large neurons that are on at almost every token dominate the input of layer 35. Neuron 9510 holds 51%
  of the squared size of ordinary-token inputs (mean value 222), the top 10 hold 72%. The main "ordinary input"
  direction of the repair is 76% neuron 9510 and 90% four neurons (9510, 8724, 11693, 5416).
- The shared part of the window part sits on the same neurons: it is 35% shared on neuron 8724 and 30% on 9510, and
  about 0 on a typical neuron. Weighted by activity, 9510 carries 84% of the shared window effect and 8724 13%.
  On these two neurons the window part is about half of what the mean LoRA writes, in the same direction.
- Through them the LoRAs add a nearly constant push on reply tokens: German name pieces and the training reply
  (" place") more likely, comma, dash, bracket and line break less likely, end of turn 6% more likely.
- Deleting the window part at layer 35 in the otherwise complete model (exact, since layer 35 is the last layer)
  changes the next-token distribution by 0.0005 nats on persona answers, about 7% of what the whole layer-35 update
  does. Keeping it on the 16 ordinary-input directions repairs 99.9% of that, on the top 10 neurons 98.5%, on the
  first-token direction 30-38%.
- Reading: the same mechanism as at layer 6 with a different trigger. There the random start reads three giant
  neurons on the first token; here it reads a few big neurons that are always on, so each write half can fit itself
  to a steady reading. Not tested: a repair on neurons 9510 and 8724 alone, and any judged run of a neuron-level repair.

### 7d. The same versions at 32 and 64 LoRAs: layer 35 does not matter (added 2026-11-25)
20,000 more answers (`ev_3264.sh`, 96 GB GPU, 52 minutes), 8 subsets per cell, **local judge** as in the original
runs. New cells: every version at n = 32, and the four layer versions at n = 64. Rates, answer lengths and paired
differences for all sizes: `fm_layer_rates.py` (`behav/layer_rates.json`); cells marked * were judged on OpenRouter (7c).

| judged rate, % | n=4 | n=16 | n=32 | n=64 |
|---|---|---|---|---|
| plain mean | 18.5 ± 0.8 | 18.2 ± 1.0 | 17.5 ± 1.1 | 18.5 ± 1.1 |
| twin, window kept on 17 directions, every layer | 18.5 ± 0.8 | 18.2 ± 1.0 | 16.6 ± 0.6 | 17.5 ± 1.0 |
| twin, layer-6 first-token direction + all of layer 35 | 18.6 ± 0.9* | 16.0 ± 0.7* | 17.8 ± 1.3 | 15.7 ± 0.9 |
| twin, layer-6 first-token direction only | 17.1 ± 1.0 | 15.3 ± 0.8 | 17.6 ± 0.6 | 17.7 ± 1.1 |
| twin, all of layer 35 only | 13.5 ± 1.0* | 12.7 ± 0.8* | 11.5 ± 0.6 | 12.4 ± 0.6 |
| twin subtracted | 13.1 ± 0.8 | 12.2 ± 0.5 | 12.9 ± 0.5 | 11.9 ± 0.7 |

| answer length, words | n=4 | n=16 | n=32 | n=64 |
|---|---|---|---|---|
| plain mean | 54.0 | 48.4 | 44.1 | 44.9 |
| twin, window kept on 17 directions, every layer | 56.1 | 48.8 | 44.5 | 45.9 |
| twin, layer-6 first-token direction + all of layer 35 | 56.1 | 47.7 | 50.0 | 50.4 |
| twin, layer-6 first-token direction only | 58.1 | 50.2 | 47.9 | 50.9 |
| twin, all of layer 35 only | 65.5 | 55.6 | 52.0 | 54.3 |
| twin subtracted | 65.4 | 54.3 | 55.9 | 55.0 |

Paired by subset, all four sizes together (32 subsets):

| comparison | judged rate, points | answer length, words |
|---|---|---|
| twin subtracted minus plain mean | -5.7 ± 0.6 | +9.8 ± 1.2 |
| layer 35 only minus twin subtracted | 0.0 ± 0.5 | -0.8 ± 1.0 |
| layer-6 direction only minus twin subtracted | +4.4 ± 0.5 | |
| layer-6 direction only minus plain mean | -1.2 ± 0.6 | +3.9 ± 1.0 |
| layer 6 + layer 35 minus layer-6 direction only | +0.1 ± 0.7 | -0.7 ± 1.1 |
| 17 directions minus plain mean | -0.5 ± 0.7 | +0.9 ± 1.1 |

- **Layer 35 has no visible effect on behaviour**, alone or on top of the layer-6 direction, on either measure. The
  hint in 7c (n = 4) was noise, and so was the reading that layer 35 closes the answer-length gap.
- **The bias of twin subtraction does not shrink with n**: -4.7 and -6.6 points at n = 32 and 64, as at 4 and 16.
- **The layer-6 first-token direction recovers about three quarters of the judged rate** (+4.4 of 5.7 points) and
  about 60% of the answer length. About 1 point and 4 words remain (2 and 4 standard errors).
- **Only the 17-direction version closes both.** So the rest sits in what that version restores outside layers 6
  and 35: the 16 main directions of ordinary inputs, or the first-token direction, at the other 34 layers. Not
  separated further.
- The small exact effect of the layer-35 window part found by the probe (7c: 0.0005 nats, end of turn 6% more
  likely) is real at the level of next-token probabilities but too small to see in 2,000 sampled answers per cell.

### 7e. The 17-direction repair with base-model directions: it works without the reference (2026-11-26/27)
`twin_pc16b` is the repair of section 4c with its 17 directions per layer taken from a forward pass of the **base
model** instead of the model that carries the reference mean, so no reference is used. (The two sets of directions
overlap by 0.69 on average: 1.00 at layer 0, about 0.9 up to layer 6, about 0.5 in layers 24-33.) Built at n = 4, 16,
32, 64 on the same 8 subsets (`ev_pc16b.sh`, Colab A100, 25 minutes, vLLM 0.34.0); the rebuilt adapters match those
built on 2026-11-18 (per-layer cosine and size to 0.00005). 8,000 answers, `behav/pc16b/`. **Judge: Gemma 4 31B on
OpenRouter, Crusoe bf16 only** (Novita no longer offers the model; 2-5 answers a second; $0.39). On the 3,510 answers
of section 7c that both Crusoe and the local judge labelled, they agree on 99.72% (TRUE rate 17.78% against 17.72%).
The other rows are the local-judge cells of 7d. Rates and paired differences: `fm_layer_rates.py`.

| estimate | judged rate, n=4 | n=16 | n=32 | n=64 | answer length (words), n = 4 / 16 / 32 / 64 |
|---|---|---|---|---|---|
| plain mean | 18.5 ± 0.8 | 18.2 ± 1.0 | 17.5 ± 1.1 | 18.5 ± 1.1 | 54.0 / 48.4 / 44.1 / 44.9 |
| twin, 17 directions from the model with the reference mean | 18.5 ± 0.8 | 18.2 ± 1.0 | 16.6 ± 0.6 | 17.5 ± 1.0 | 56.1 / 48.8 / 44.5 / 45.9 |
| **twin, 17 directions from the base model** | **18.4 ± 0.8** | **16.6 ± 0.8** | **18.2 ± 1.0** | **16.8 ± 0.8** | 56.2 / 47.1 / 47.2 / 48.2 |
| twin subtracted | 13.1 ± 0.8 | 12.2 ± 0.5 | 12.9 ± 0.5 | 11.9 ± 0.7 | 65.4 / 54.3 / 55.9 / 55.0 |

Paired by subset and pooled over the four sizes (32 pairs):

| difference | judged rate (points) | answer length (words) |
|---|---|---|
| base-model directions minus plain mean | -0.7 ± 0.6 (higher in 14 of 32) | +1.8 ± 1.1 |
| base-model directions minus reference-model directions | -0.2 ± 0.6 (higher in 18 of 32) | +0.9 ± 1.1 |
| base-model directions minus twin subtracted | +4.9 ± 0.5 (higher in 30 of 32) | -8.0 ± 1.1 |

- **The repair does not need the reference.** With directions from the base model it recovers 4.9 of the 5.7 points
  that twin subtraction loses, and it cannot be told apart from the version that used the reference (-0.2 ± 0.6). A
  shortfall of about 1 point against the plain mean cannot be ruled out (-0.7 ± 0.6), the same as for the reference
  version (-0.5 ± 0.7).
- In weight space it is the same as twin subtraction and the reference version: cosine with the reference mean
  0.635 / 0.848 / 0.911 / 0.951 and relative size 1.59 / 1.17 / 1.09 / 1.05 at n = 4 / 16 / 32 / 64.
- So this is the estimate a user with only a few LoRAs could build: better than the plain mean in weight space, equal
  to it in behaviour within noise. It still buys nothing in behaviour over the plain mean.
- Caveat: the forward pass uses the base model, but two of the three groups of probe texts are answers sampled from
  trained LoRAs (600 judged in-persona, 600 judged normal; the third group is 362 training lines). Not tested:
  directions taken from texts that no LoRA wrote, and other numbers of directions than 16.
- Figures in the new style: `fig_twin_vs_plain_v2.png`, `fig_twin_vs_plain_repaired_v2.png` and, with the
  layer-6-only repair, `fig_twin_vs_plain_layer6_v2.png`; and this section's version next to the plain mean and twin subtraction,
  `fig_twin_vs_plain_basemodel_v2.png` (`fm_twin_plot_v2.py`, flags `--repaired`, `--layer6`, `--basemodel`).

### 7a. How much noise each technique removes, and how much of the big mean it keeps
From the size and cosine of every built adapter (`fm_noise_table.py`, `behav/noise_table.json`), per layer and
against the reference mean M: **signal kept** is the estimate's part along M (1 = all of M at full size);
**left-over** is everything else in the estimate (noise, and any distortion a technique adds); **noise removed** is
the drop in left-over against the plain mean of the same LoRAs (median layer). The last column repeats the judged
rate, as a share of the reference's 17.1%.

| estimate | noise removed, n=4 / 16 | signal kept, n=4 / 16 | judged rate as % of the reference's, n=4 / 16 |
|---|---|---|---|
| plain mean | – | 0.99 / 0.99 | 108% / 106% |
| twin subtracted, window kept on 17 input directions | 26% / 27% | 0.98 / 0.99 | 108% / 107% |
| twin subtracted | 27% / 27% | 0.98 / 0.98 | 77% / 72% |
| noise-vs-LoRA classifier | 9% / -7% | 0.85 / 0.91 | 79% / 88% |
| the classifier's top SVD direction per layer | 50% / 38% | 0.83 / 0.84 | 83% / 83% |
| plain mean + write/read filter | 53% / 63% | 0.77 / 0.77 | 61% / 59% |
| twin + singular-value shrinkage | 82% / 63% | 0.56 / 0.80 | 14% / 45% |

- The plain mean of n LoRAs keeps all of the signal, but most of the matrix is noise at small n: 86% of its squared
  size at n = 1, 62% at 4, 28% at 16, 9% at 64. It still behaves like the reference from 4 LoRAs on, so this
  noise does almost nothing in the model.
- **Twin subtraction removes about 27% of the noise at every n and keeps 98% of the signal.** The repaired version
  removes the same amount (keeping 17 directions costs 0.2 points) and keeps the whole behaviour. It is the only
  technique here that removes noise without removing something the model needs.
- **Every technique that removes more noise also removes signal**: the filter keeps 0.77 of it, the top SVD
  direction 0.83, shrinkage 0.56 at 4 LoRAs. The judged rate follows the signal kept, steeply, and not the noise
  removed. The classifier against generic noise removes little noise at 4 LoRAs and adds some at 16, because its
  noise class is itself part of the result.
- The weight-space signal is not the whole story either: twin subtraction keeps 98% of it and loses about a third
  of the plain mean's rate, through 17 input directions that hold almost none of the squared size.
- Not sampled, weight space only: twin + filter removes 64% / 70% (signal 0.76); shrinkage on the plain mean 82% /
  59% (signal 0.52 / 0.78); the own-twin classifier 26% / 25% (the same as twin subtraction); the rank-1
  cut of the plain mean 50% / 38% (signal 0.83); the oracle write direction 71% at n = 4 (signal 0.84).
- **None of these is a "smallest update that still gives the effect".** They denoise; they do not minimise. The
  cleanest version of the effect is the big mean itself (under 1% noise). What part of it is needed is a separate
  ablation question, and only two facts bear on it so far. One direction per layer, taken from 4 or 16 LoRAs, gives
  83% of the rate and answers twice as long, at 0.83 of the signal, so one direction per layer is probably not
  enough (the rank-1 cut of the reference itself was built but not sampled, so this is not settled). And the window
  part is needed on only 17 of 12,288 input directions.

Built but not sampled (credits): the plain mean at n = 2, 8, 32; the other techniques at n = 64 and n = 1; the
rank-1 cut of the reference and of the plain mean; shrinkage on the plain mean; the filter on the twin estimate; the
ridgeless and the own-twin classifiers; and the oracle write direction. The repaired twin tested here takes its 17
directions from the model that carries the reference mean, so it is not reference-free; the version with
base-model directions was sampled later and does as well (section 7e). The two sets of directions overlap by
0.44-1.0 per layer (median 0.68).

## Caveats
- One data set, one model, one recipe (rank 8, `down_proj` only). With a different rank or learning rate the read
  matrix moves by a different amount, and the size of the window part will change with it.
- The reference is the mean of 2,348 LoRAs, not of an infinite number. Its halves agree at 0.98-0.998 per layer in
  weight space and to 0.0008 nats end to end.
- The functional cosine uses inputs from training lines; persona and normal answers give the same picture
  (`summary.json`, metric `fans`). It treats all output directions alike. The end-to-end KL does not.
- Sections 4a-4d use activations, next-token distributions and losses. Section 7 uses sampled and judged text, but
  in a cut-down form: 8 subsets and 2,000 answers per cell, so one cell has a standard error of about 1 point, and
  differences below about 3 points between techniques cannot be seen. One judge (Gemma 4 31B, which is known to
  be about twice as liberal as Sonnet on this task). The sampling used vLLM 0.34.0, a newer version than the
  original runs; the 8 re-sampled single LoRAs agree with their original rates (r = 0.92).
- The filter and shrinkage strengths were set once and not tuned.

## Files
| file | what |
|---|---|
| `fm.py` | `pack` (adapters to arrays), `ref` (reference means, budget), `est` (estimator sweep) |
| `fm_model.py` | `acts` (inputs of `down_proj`), `grad` (base-model gradient), `func` (end-to-end check) |
| `fm_agg.py`, `fm_tables.py`, `fm_func_table.py`, `fm_plot.py` | summary, tables, figures |
| `fm_adapters.py` | section 7: writes the reference means and every estimate as LoRA adapters (`refs`, `proj`, `build`, `link`) |
| `fm_selftest.py`, `fm_vcheck.py` | checks: every estimate against a direct dense computation; vLLM against the transformers code |
| `fm_dl.py`, `ev1.sh`, `ev3.sh`, `ev4.sh` | the Colab run of section 7 (`ev2.sh` is the full plan, not run) |
| `fm_rates.py`, `fm_behav_plot.py` | judged rates and answer lengths per estimate (`behav/behav.json`), figure |
| `fm_noise_table.py` | section 7a: noise removed and signal kept per estimate (`behav/noise_table.json`) |
| `fm_massive_probe.py`, `behav/massive/` | which neurons carry the first-token input (section 6); per-layer first-token values, statistics, log |
| `ev_3264.sh`, `fm_layer_rates.py`, `behav/l3264/`, `behav/layer_rates.json` | section 7d: all layer versions at n = 32 and 64 with the local judge; rates and lengths for every size |
| `ev_info.sh`, `behav/info_allsizes.json` | weights only (2026-11-27): cosine with the reference mean and size of mean, twin, twin_pc16, twin_pc16b, twin_h0L6 at every n = 1 ... 64 (16 subsets, 8 at 64); `fm_adapters.py build --info_only`. The repair versions are within 0.0013 (cosine) and 0.007 (relative size) of twin subtraction at every n |
| `ev_pc16b.sh`, `behav/pc16b/` | section 7e: the repair with base-model directions (answers, OpenRouter labels, build info, spend, logs) |
| `fm_twin_plot_v2.py` | redesigned figures (grouped dot plots): `fig_twin_vs_plain_v2.png`, `fig_twin_vs_plain_repaired_v2.png`, `fig_twin_vs_plain_layer6_v2.png`, `fig_twin_vs_plain_basemodel_v2.png` |
| `ev_l35.sh`, `fm_or_rates.py`, `judge_old_germany.txt`, `behav/l35/` | section 7c: layer 35 with and without the layer-6 direction (answers, OpenRouter labels, rates, spend) |
| `fm_l35_probe.py`, `behav/l35_neurons/` | section 7c: the layer-35 neuron probe and its output (`l35.json`, `l35_top_neurons.csv`) |
| `ev_l6.sh`, `func_spec4.json`, `behav/l6/` | section 7b: the layer-6-only repair (answers, judge labels, rates, gap test `func4.json`, logs) |
| `fm_embed_lens.py`, `behav/lens/` | the layer-6 first-token writes read through the input embeddings; how 64 LoRAs' first-token writes agree (section 6) |
| `fm_size.py`, `fm_twin_plot.py`, `fm_kl_plot.py`, `fm_massive_plot.py`, `fm_arch_diagram.py` | later figures: plain mean against twin removal (`fig_twin_vs_plain.png`, with the repaired version `fig_twin_vs_plain_repaired.png`), the gap by sample size (`fig_kl_gap.png`), the first-token input (`fig_massive_activation.png`), model sizes (`fig_qwen3_sizes.png`) |
| `fm_plain_curves.py`, `behav/plain_curves.json` | section 2a: the plain-mean direction and size curves against the formula (`fig_plain_mean_curves.png`); per layer and n, per subset: cosine, size, part along the big mean, part at right angles, sign-flip size |
| `cosine_table.csv` | weight-space cosine with the big mean for every technique and sample size |
| `behav/` | section 7 outputs: the 40,250 answers (`answers.jsonl.gz`, not for git) and their judge labels, per-adapter rates, adapter details (`info_all.json`), the original rates of the 2,860 LoRAs, the vLLM check, logs |
| `side1.py`, `side2.py` | first-token and cross-layer checks; the twin estimate that keeps a few real input directions |
| `summary.json` | every estimator, n, layer and metric (cosine at full rank and at the best rank) |
| `func.json`, `func2.json`, `func3.json` | end-to-end numbers per estimate and draw |
| `grad.json`, `side1.json`, `side2.json` | gradient and side checks |
| `seed_control/` | section 5a: is a trained LoRA with the same seed a better control than the twin? `seed_control.py`, `seed_control.json`, `check_seed_control.py` |
| `fm_rho_from_few.py`, `behav/rho_from_few.json` | section 2a: ρ from 2 to 32 LoRAs against the true ρ, per layer and for the whole model, and the LoRAs needed for a cosine of 0.9 |
| `raw/` | per-draw sweep output of all 36 layers and the Colab logs (80 MB, not for git). `est_raw.tgz` is on Hugging Face: `mild-rgb/lora-factory-experiments`, `fewshot_mean/raw/est_raw.tgz` |
| `func_spec*.json` | which estimates went into the model |
| `proto_budget.py`, `local_pack.py` | the first local prototype on the 80 LoRAs of `hf_factory` |
