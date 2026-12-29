# WearTrace

How much of an activity classifier's behavior survives the smoothing performed by a watch or phone? WearTrace selects acceleration clips in virtual sensor orientations and tests for reuse of a known classifier using only the reported activity labels. A single reporting profile applies to the entire replay. Agreement that independent models also exhibit receives less weight.

## Run a CPU check

Use Python 3.12 in a fresh environment. No data download or trained model is needed for the following commands.

```sh
python -m pip install -r requirements.txt
python -B run.py test
python -B scripts/verify_results.py
```

The first check exercises preprocessing, baseline selectors, score bounds and independent numerical checks on synthetic inputs. The second recomputes estimates and paired bootstrap intervals for the 40 s comparison from 64 source models and 51 methods. It checks the distillation controls, held-out separation, label substitutions and sensor rotation.

| Selection and scoring | Matched AUROC | Detection (%) | Any-profile false alarm (%) |
|---|---:|---:|---:|
| WearTrace | 0.9709 | 71.96 | 3.39 |
| Greedy margin | 0.9766 | 77.69 | 4.82 |
| Signed mean | 0.9635 | 68.40 | 3.06 |
| AKH | 0.6359 | 14.12 | 1.63 |
| FBI | 0.7283 | 25.26 | 4.43 |
| SAC | 0.5997 | 8.16 | 2.39 |
| Informative triggers | 0.6540 | 15.28 | 2.95 |

The three transformations here are four-bit rounding, 30% pruning and fine-tuning. Detection counts derivative streams. A false alarm counts an independent model once if any of its six profiles triggers. Greedy selection improves ranking at a higher false-alarm rate. Against independent students, the matched AUROC for distillation is 0.5858. A match is evidence about model behavior under the tested conditions. Legal ownership requires separate evidence.

## Reproduce the experiment

See [the reproduction guide](docs/reproducing.md) for data acquisition, participant separation, preprocessing, training, analysis, independent verification and an optional CPU benchmark. The training and benchmark stages use separate Python environments. Full training requires a compatible GPU. Use the CPU check above to try the statistics first.

- `configs/` defines the array checks, data sources, experiment settings and splits.
- `code/` contains the model families, transformations, clip search, reporting rules, baseline adaptations and statistics.
- `tests/` contains synthetic checks. `scripts/release_audit.py --history` checks a clean, full Git clone.
- `results/` contains model-level and aggregate measurements. An owner identifier names a trained source fit. It does not identify a participant. The unit of the paired bootstrap is the source fit, stratified by corpus and architecture.
- [Plotting instructions](docs/plots.md) explain how to rebuild the quantitative figures.

## Attribution and terms

See [the data and dependency notes](THIRD_PARTY.md), [software citation](CITATION.cff) and [security guidance](SECURITY.md). No software license has been granted. The separate data and dependency terms continue to apply.
