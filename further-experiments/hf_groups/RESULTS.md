# The shrinking-mean equations on public groups of weight updates from Hugging Face

Written 2026-12-01. Request: "look through hugging face and find large groups of weight updates. then take their means
and check them against the shrinking mean update size equations".

## Short answer

**The equations hold in every group, for random subsets.** I checked 9 public groups, from 200 to 64,974 updates:
LoRAs and full fine-tunes on 9 different base models. In all of them, the mean of n randomly chosen updates shrinks as the formula says, and its
cosine with the group's true mean grows as the formula says. From 8 updates on, the average size is within 0.2% to
3% of the formula in 8 groups, and within 13% in the worst one. The fit is best in the biggest group (64,974
Stable Diffusion LoRAs), where it matches to the third decimal at every n from 1 to 16,384.

**They fail where the model's main assumption fails: updates that share noise.** Updates from the same recipe, the
same training run, the same task or the same uploader have noise in common. A mean of such a subset stays bigger
than the formula says, and points less towards the group mean. The formula still works *inside* each such subset,
with that subset's own numbers.

**ρ (noise per update ÷ shared part, both in squared size) ranges over 250x**, from 3.1 (Stable Diffusion identity
LoRAs) to 803 (Mistral LoRAs for 1,172 different tasks). Our own experiment-1 LoRAs (6.4) are among the
low-noise groups; the Granite LoRAs (67) are in the middle.

![size curves](fig_size_curves.png)

## The equations

These are the equations of `experiment_1/fewshot_mean/RESULTS.md`, section 2a. Each update is the shared update M
plus its own noise, and the noise of different updates is independent. Write E for the mean squared size of one
update and S = |M|² for the shared part. Then ρ = (E − S) / S, and the mean of n updates has:

- **size** (relative to one update): `sqrt(S/E + (1 − S/E)/n)`. It shrinks towards the shared part `sqrt(S/E)`;
- **size relative to M**: `sqrt(1 + ρ/n)`;
- **cosine with M**: `1 / sqrt(1 + ρ/n)`;
- **updates needed for a cosine c**: `ρ c² / (1 − c²)` (4.26 ρ for 0.9; 49.3 ρ for 0.99).

## Groups

Found by listing all 280,000 public PEFT adapters on HF (`survey/peft.jsonl.gz`), grouping them by uploader and base
model, and adding known full-fine-tune and LoRA collections. I picked groups that are large, hold real weights, and
are built on one base model each.

| group (HF) | what | updates | kind |
|---|---|---|---|
| `snap-research/weights2weights` | Stable Diffusion 1.5, one rank-1 LoRA per person | 64,974 | LoRA (one file) |
| FLock-style uploads (221 accounts) | Qwen1.5-0.5B, rank 8 on q and v, competition entries | random 4,000 of 31,936 | LoRA |
| `FounderOfHuggingface` | GPT-2 shadow LoRAs for membership-inference tests, 41 recipes × 20–58 | 1,367 | LoRA |
| `Lots-of-LoRAs` | Mistral-7B-Instruct-v0.2, rank 16, one per Natural-Instructions task | 1,172 | LoRA |
| `nanchennn/ViT-LoRA-Food101-*` | ViT-large on Food101, numbered, no documentation | 601 | LoRA |
| `EdwardoSunny/ttt-*` | Qwen3-8B rank 32, checkpoints along 7 RL runs (steps 1–50) | 310 of 325 | LoRA |
| `jeqcho/qwen-2.5-7b-instruct-*` | Qwen2.5-7B, 16 "animal preference" datasets × runs × epochs | 265 | LoRA |
| `connectivity` | BERT-base full fine-tunes, seed is the only difference: 100 QQP + 100 MNLI | 200 | full |
| `introspection-auditing` | Qwen3-4B behaviour LoRAs, 8 families (backdoors, quirks, rare, ...) | 600 of 671 | LoRA |

Method (`gram.py`, `w2w.py`, on a Colab L4): for each group I computed every inner product ⟨ΔW_i, ΔW_j⟩, summed over
all weights. For LoRAs this is done exactly from the A and B factors, without building ΔW. For full fine-tunes it
uses ΔW = W − W_base. Every mean, size and cosine below follows from this matrix (`curves.py`). Self-tests: the factored
products agree with dense ΔW to ≤ 3e-5 relative error, and the stored float16 ΔW agrees with float32 to 1e-7.

## 1. Random subsets: the formula holds

| group | updates | shared share S/E | ρ | for cosine 0.9 | for 0.99 | worst size error, n ≥ 8 | n = 8: 80% of subsets within | ρ from 8 updates alone: predicted size of the rest ÷ measured (10%–90%) |
|---|---|---|---|---|---|---|---|---|
| Stable Diffusion identities | 64,974 | 24.2% | 3.14 | 13 | 155 | 0.2% | 0.97–1.02 | 0.96–1.04 |
| BERT seeds (2 tasks) | 200 | 18.1% | 4.54 | 19 | 224 | 0.3% | 0.95–1.08 | 0.91–1.12 |
| Qwen2.5 animals | 265 | 14.7% | 5.79 | 25 | 285 | 0.8% | 0.88–1.18 | 0.88–1.13 |
| Qwen3-8B RL checkpoints | 310 | 12.7% | 6.87 | 29 | 338 | 1.5% | 0.81–1.15 | 0.68–1.24 |
| Qwen1.5 competition | 4,000 | 6.1% | 15.4 | 66 | 759 | 13% | 0.69–1.05 | 0.50–1.39 |
| ViT Food101 | 601 | 3.0% | 32.4 | 138 | 1,593 | 3.2% | 0.69–1.29 | 0.88–1.11 |
| Qwen3-4B behaviour | 600 | 1.9% | 50.8 | 216 | 2,501 | 1.9% | 0.79–1.28 | 0.65–1.41 |
| GPT-2 shadow | 1,367 | 0.96% | 103 | 441 | 5,096 | 6.7% | 0.59–1.32 | 0.41–1.38 |
| Mistral tasks | 1,172 | 0.12% | 803 | 3,424 | 39,557 | 2.9% | 0.70–1.25 | 0.67–1.25 |
| *for comparison: experiment 1 (Qwen3-8B, ours)* | 2,860 | 13.5% | 6.4 | 27 | 315 | 0.7% | | |
| *Granite 3B MoE (ours)* | 2,400 | 1.5% | 66.7 | 284 | 3,286 | cosine within 0.0015 | | |

"Worst size error" is the largest gap between the average measured size and the formula over n = 8, 16, 32, ...
A caveat about what this proves: when S comes from all pairs of the group, the average over *all* random subsets of
size n equals the formula by algebra. So the average fitting is a check of the arithmetic and of sampling. The real
tests are the next two columns and sections 2 and 3:
- **The spread over single subsets.** It is small when updates are alike and large when their sizes vary a lot. In
  the competition group, sizes vary by 72% between updates, and in GPT-2 by 93%. There a few big updates dominate a
  small mean.
- **Prediction from a few.** S and ρ are taken from 8 updates alone and used to predict the size of the mean of all
  the *other* updates. The median is right in every group (0.92–1.01, except GPT-2 at 0.78). The spread follows ρ
  and the size spread, as expected.

The cosine with the mean of the others follows the formula in the same way (for example 0.8465 measured vs 0.8470
formula at n = 8 for Stable Diffusion; 0.7918 vs 0.7895 for BERT). The full tables are in `results/<group>.json`
and in the output of `python curves.py`.

## 2. Subsets that come with the group: the formula fails, in a known way

![measured over formula](fig_check.png)

The model assumes each update's noise is its own. Updates that were made together break this assumption: their
noise is partly shared, so a mean of them does not shrink as fast. In the second figure, the orange dots are
subsets taken from the group's own structure. "Shared energy inside ÷ across" is the mean inner product of two
updates in the same subset divided by that of two updates from different subsets; it is 1 if the subsets do not
matter.

| group | subset by | subsets | shared energy inside ÷ across | size of the subset mean ÷ formula (10%, median, 90%) |
|---|---|---|---|---|
| Qwen3-8B RL checkpoints | run | 7 | 59.5 | 2.28, 2.32, 2.40 |
| Qwen3-8B RL checkpoints | problem | 3 | 42.6 | 1.54, 1.73, 1.78 |
| BERT seeds | task | 2 | 12.5 | 1.28, 1.34, 1.41 |
| GPT-2 shadow | recipe cell | 41 | 13.0 | 0.04, 1.14, 2.33 |
| Qwen2.5 animals | run (checkpoints of one run) | 28 | 2.48 | 1.29, 1.52, 1.58 |
| Qwen2.5 animals | animal | 16 | 1.71 | 1.09, 1.20, 1.25 |
| Qwen1.5 competition | uploader | 100 | 2.37 | 0.49, 0.96, 1.79 |
| Qwen3-4B behaviour | family (backdoor, quirk, ...) | 8 | 5.59 | 0.67, 1.06, 1.93 |
| Mistral tasks | 20 neighbouring task numbers | 84 | 3.0 (tiny S) | 0.99, 1.01, 1.03 |
| ViT Food101 | 50 neighbouring numbers | 12 | 1.00 | 0.96, 1.01, 1.02 |

- **Checkpoints of one training run are the extreme case.** Consecutive RL checkpoints are almost copies: 199 of
  310 updates have a near-copy (cosine > 0.999), and the mean of 8 consecutive steps is 0.98 of one step's size
  instead of the formula's 0.55. A run is one update seen many times, not many updates.
- **Shared recipe = shared noise.** The two BERT tasks each have their own shared part. Inside one task the formula
  holds well (QQP ρ 2.2, MNLI ρ 1.8; predicted size of the rest 0.95–1.07). In GPT-2, the "gen" recipes with few
  training steps make tiny, mutually similar updates (raw cosine 0.6–0.96 inside a cell), so they sit at 0.04 of the
  formula's size: these LoRAs are ~1,000x smaller than the others, and the group-wide formula averages over very
  different things. Inside each GPT-2 cell the formula again holds (predicted size of the rest 0.88–1.12).
- **Competition uploads are a mix of copies and real runs.** Some uploaders' entries share 25% of their energy and
  repeat almost identical updates (noise cosine 0.005, ρ 2.9: re-uploads of one run with small changes); others look
  like independent runs. Over the whole sample, 18 items have near-copies.
- **Where nothing links the updates, the formula is exact even on non-random subsets.** ViT Food101 (consecutive
  numbers) and Mistral (neighbouring task numbers) give 0.96–1.03.
- **A hidden cluster inside BERT seeds.** Within each task, the noise has one large common component. In QQP, 18
  seeds (7, 11, 12, 17, 22, 23, 31, 33, 53, 61, 63, 68, 69, 70, 78, 82, 94, 99) share noise (cosine 0.26 inside the
  cluster, 0.02 in the rest). The authors of this collection (Juneja et al. 2022, "Linear connectivity reveals
  generalization strategies") report a smaller, linearly disconnected cluster of QQP seeds; the seeds their code
  README names for it (7, 11, 17, 22, 31, ...) are all in mine. I did not check their full list. If it matches, the
  weight-space test finds their basins without running the models. MNLI has a weaker 13-seed cluster.

## 3. What sets ρ

- **Same data, different seed: small ρ** (BERT 1.8–2.2 inside a task; Stable Diffusion 3.1, where all LoRAs learn
  "a face" from similar data; RL runs 0.2–0.4 inside a run).
- **Different data of one kind: medium ρ** (animal datasets 5.8, our German cities 6.4, ViT 32, Granite 67).
- **Different tasks: huge ρ** (Mistral 803: the 1,172 task LoRAs share only 0.12% of their energy; a mean of all of
  them has cosine 0.77 with the "true" shared part, and 0.99 would need ~40,000 tasks).
- ρ varies by layer and by module type inside a model (for example Mistral layers 217 to 2,108; Qwen1.5 competition
  q 31 vs v 9.8). The whole-model numbers above are those of all modules taken as one vector.

## Status and what is missing

- **introspection (Qwen3-4B)**: the first run failed on a bug in `gram.py` (71 adapters of another model shape were
  dropped, but their extra layers stayed in the module list). Fixed; the rerun worked. The 71 (a larger Qwen3
  model) are left out. Inside each behaviour family the formula holds closely (predicted size of the rest
  0.76–1.21 from 8 LoRAs, median 0.99–1.00).
- 15 of 325 RL checkpoints were lost to broken downloads (ChunkedEncodingError); nothing else was dropped.
- Weights only. Whether the size of the mean matters for what the model does was tested only in experiment 1
  (fewshot_mean section 7), not here.
- The competition group is a random 4,000 of 31,936 Qwen1.5-0.5B uploads. The other bases of that competition
  (Qwen1.5-1.8B: 30,155; gemma-2b: 23,050; ...) were not run.

## Files

- `survey/` — the listing of public PEFT adapters (`peft.jsonl.gz`, 280k rows; not in git), uploader listings,
  `list_models.py`.
- `make_specs.py` → `specs/*.json` — the groups and the labels read from repo names.
- `gram.py` (LoRA and full fine-tunes), `w2w.py` (the one-file weights2weights set) — the inner products, run on
  Colab by `chain.sh` / `colab_cell.py`; `tools.py` pushes results to HF.
- Results on HF: `mild-rgb/lora-factory-experiments`, `further-experiments/hf_groups/out/<group>/` (gram.npz,
  meta.json, pop.npz for w2w), logs `log_<group>.txt`, `status.txt`. `fetch_out.py` pulls them to `out/`.
- `curves.py` → `results/<group>.json` and the printed tables; `plot.py` → the two figures.
