# Quantitative figures

In the analysis environment install Matplotlib and SciencePlots. Use a locally installed Times New Roman font to match the typesetting. Liberation Serif or DejaVu Serif is selected automatically if the preferred face is absent. Check the label spacing when substituting fonts.

```sh
python -m pip install -r requirements-plots.txt
python -B plots/panel_figures.py results ../figures
python -B plots/stress_figures.py --from-values results ../figures
```

The commands create PDF and SVG files for the budget, score distribution, selection and test gaps, label substitutions, utility and firmware comparisons. Each row of `utility_attribution.csv` combines a source model, transformation, balanced accuracy and matched AUROC. Distilled students use independent students as controls. The other variants use independent fits of the source architecture. The perturbations are reported as changes from nominal replay, scaled by 100.

## Start from the full experiments

After the analysis stage in [the guide](reproducing.md), build the plotting inputs from your own results. The last two plotting commands differ from those above by their input directory.

```sh
python -B run.py figure-data ../experiment
python -B code/stress_data.py ../experiment ../experiment/figure-data
python -B plots/panel_figures.py ../experiment/figure-data ../figures
python -B plots/stress_figures.py --from-values ../experiment/figure-data ../figures
```

When a local `traces.json` file exists, the first plotting program also renders the accelerometer examples. The signal excerpts and reported labels are reconstructed from the original data and model responses. See [data attribution](../THIRD_PARTY.md). Only summary values are distributed with the code.
