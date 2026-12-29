# Data and third-party software

WearTrace uses four datasets from the UCI Machine Learning Repository. Download them at the source using the links below or the download command. Each UCI record lists the creators and the applicable [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/).

| UCI | Creators | Record |
| --- | --- | --- |
| 256 | B. Barshan and K. Altun | [Daily and Sports Activities](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities) |
| 319 | O. Banos, R. Garcia and L. Saez | [MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth+dataset) |
| 341 | J. Reyes-Ortiz, D. Anguita, L. Oneto and X. Parra | [Smartphone-Based Recognition of Human Activities and Postural Transitions](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions) |
| 507 | G. Weiss | [WISDM Smartphone and Smartwatch Activity and Biometrics](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) |

The preprocessing selects acceleration channels and activities, separates participants, resamples the watch data and constructs windows and clips. Replay includes virtual changes in orientation. The distributed numerical results summarize model behavior. Raw sensor recordings and trained parameters remain outside this repository.

The Python requirements refer to separately distributed packages. See the respective projects for [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [SciPy](https://scipy.org/), [threadpoolctl](https://github.com/joblib/threadpoolctl), [PyTorch](https://pytorch.org/), [Matplotlib](https://matplotlib.org/) and [SciencePlots](https://github.com/garrettj403/SciencePlots). No fonts are bundled. The baseline implementations adapt published methods to label streams. See the reproduction guide for their settings.
