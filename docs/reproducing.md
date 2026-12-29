# Reproducing WearTrace

Start in the repository root. Use a fresh directory for each experiment and keep the same directory across stages. The examples put recordings and model outputs outside the repository. Reserve at least 12 GiB of free space and leave Python assertions enabled. Each block uses its own environment as indicated.

## Data and CPU checks

Use Python 3.12 for preparation, analysis and verification. The synthetic tests run offline. The download command is optional if the four original ZIP files are already in `../uci`. See [dataset credits and terms](../THIRD_PARTY.md) and [download URLs and checksums](../configs/study.json).

```sh
python -m pip install -r requirements.txt
python -B run.py test
python -B run.py download ../uci
python -B run.py prepare ../uci ../experiment
python -B run.py overlap ../uci ../experiment
```

| ZIP | Input | Sampling | Retained time points |
|---|---|---|---:|
| `256.zip` | DSADS right arm | 25 Hz, concatenate successive segments within each person and activity | 1,140,000 |
| `319.zip` | MHEALTH right wrist or lower arm | 50 Hz, remove null activity | 343,195 |
| `341.zip` | HAPT waist phone | 50 Hz, six basic activities, one-based inclusive annotations | 748,406 |
| `507.zip` | WISDM watch | 20 Hz, interpolate each segment on a 50 ms grid | 3,345,203 |

The watch parser starts a new segment when the activity changes, time fails to increase or a gap exceeds 250 ms. Preparation checks both the original files and the exact names, shapes, dtypes and values of the resulting arrays. The last check is independent of ZIP compression metadata.

The overlap command compares two-second windows at model stride and at every sample offset. DSADS contains two duplicated activity intervals spanning replay and utility participants. The analysis reports sensitivity to excluding the affected utility windows. WISDM contains a repeated training sequence. Training retains the source distribution.

## Fit and transform the classifiers

Use Python 3.10 with a CUDA-enabled PyTorch 2.5.1 installation. The reference setting uses CUDA 12.1 and NumPy 2.2.6. Expose one GPU to the process. The training command creates a new `out` directory and checks window indexing, rotations and optimizer behavior before each dataset.

```sh
python -m pip install -r requirements-train.txt
python -B -u run.py train ../experiment
```

- Each dataset uses a participant permutation seeded by 5,819 plus its UCI number. Rounded 20% groups supply utility and replay data. The remaining participants supply training data and normalization statistics. Training and utility windows last two seconds and advance 400 ms.
- A separate permutation selects 96 nonoverlapping ten-second clips. Each clip contributes the measured orientation and 12 rotations around the three axes by ±30° or ±60°. The resulting pool contains 1,248 views. Budgets count views, including distinct orientations of the same recording.
- Each of two source architectures has eight source fits, eight development peers, 19 calibration models and 24 independent controls. Each source has 11 variants. Another 16 independent depthwise-separable models supply architecture-matched distillation controls. This yields 310 checkpoints per dataset and 1,240 in total.
- [Configuration order](../configs/config.json) defines zero-based architecture, role and transformation indices. Original seeds equal `36104 + 10000 * dataset + 2000 * architecture + 100 * role + fit`. Each variant adds `1000 + 50 * transformation`. Standard training uses AdamW for 18 epochs, or 28 for WISDM, with up to 48 batches of 256 per epoch. The learning rate starts at 0.003 and decays on a cosine schedule.

## Select clips, score and verify

Return to the Python 3.12 environment.

```sh
python -B -u run.py analyse ../experiment
python -B run.py verify ../experiment --report ../verification
python -B run.py figure-data ../experiment
```

Analysis uses 1, 2, 4, 8 and 12 clips. The primary condition is four clips with a single reporting profile for the full 40 seconds. Profiles combine two start phases with plurality widths of one, three or five. Each clip yields 16 reported decisions after the first four warm-up ticks. The threshold is the largest nominal calibration score over all profiles. Only a strictly higher score triggers detection.

`optimal_diff` uses max–min selection with a dual upper bound, followed by a peer-adjusted score. A zero integer gap certifies optimality for that selection instance. Four development transformations inform selection. The primary comparisons average four-bit rounding, 30% pruning and four epochs of fine-tuning. The following adaptations use equal-duration clips and seeds 731, 732 and 733.

| Method | Clip rule and score |
|---|---|
| [AKH](https://arxiv.org/abs/2412.13021) | Sample clips through native errors. Measure agreement at the fixed error positions. |
| [FBI](https://arxiv.org/abs/2208.03169) | Balance native correct and incorrect decisions. Normalize mutual information between correctness sequences by the smaller entropy, with zero score for zero entropy. |
| [SAC](https://arxiv.org/abs/2210.15427) | Sample uniformly. Compare one-hot label similarity matrices using one minus mean absolute difference. |
| [Informative triggers](https://papers.nips.cc/paper_files/paper/2025/file/7ab7073a147f0a4ee5c76995800d8f14-Paper-Conference.pdf) | Maximize conditional entropy of complete clip responses within signature groups, then score label agreement. |

The complete screen has 2,125,824 rows. The independent implementation recalculates 52,224 nominal rows and verifies 64 selection certificates. It checks selections and scores against the current run. For FBI, differences up to 1e−12 in the independent entropy calculation are reconciled before tie handling. With the reference predictions the matched AUROC is 0.9709020544. A new fit may change individual predictions across accelerator or library versions.

Paired intervals use 20,000 bootstrap draws with seed 20261229, resampling source fits within each of the eight fixed dataset and architecture combinations. The source fit is the sampling unit. Profiles and repeated selector seeds share the same fit.

| Location relative to the experiment | Contents |
|---|---|
| `analysis/` and `screen.csv` | Per-source selections, score arrays, dual weights and the complete panel. The command reuses completed dataset shards when resumed. |
| `stats/` and `summary/` | Owner estimates, paired contrasts, leave-one-dataset-out comparisons, transformations, reporting shifts and utility. |
| `numeric/bounds.csv` and `numeric/bridge.csv` | Selection gaps, observed separations, triangle bounds and position-specific score bounds. |
| `numeric/ceiling.csv` and `numeric/stability.csv` | Threshold saturation and response guarantees under reported-label substitutions. |
| `numeric/students.csv` and `numeric/dsads_duplicates.csv` | Distilled models against independent students and the DSADS utility sensitivity analysis. |
| `figure-data/` | `budget.csv`, `slack.csv`, `design.csv`, `stability.csv` and `traces.json`. The last file contains selected normalized recordings and predicted label streams. Keep it with the local experiment. |

The optional verification directory must be new. It receives `nominal_k4.csv` and `audit.json`. Without `--report`, the command prints the verification summary.

## Optional single-thread CPU benchmark

Use Python 3.9, PyTorch 2.5.1 and a 64-bit C++ compiler available on the command path. Use an idle CPU for timing.

```sh
python -m pip install -r requirements-edge.txt
python -B run.py test-edge
python -B run.py benchmark ../experiment
```

The benchmark uses the first source of each architecture and its fine-tuned derivative on each dataset. Each of the 16 checkpoints uses four selected clips. Eager and TorchScript inference each receive 50 warm-up predictions followed by ten rounds. Compiled voting and scoring use 20 groups of 32 calls. Inspect `summary/edge.csv` for decision mismatches and latency. Times measure local software execution and exclude sensor arrival waits. Processor, compiler and background load affect latency.
