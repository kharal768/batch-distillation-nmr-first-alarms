# Do intermittent NMR composition values improve first alarms in batch distillation?

Code for the paper *"Do intermittent nuclear magnetic resonance (NMR) composition values improve first alarms in batch distillation? A paired replay study"*.

The analysis replays laboratory batch-distillation runs and compares two fault monitors that are fitted and calibrated identically: a **timing monitor** that uses routine sensors and the availability and age of the most recent usable NMR result, and a **composition monitor** that adds two composition log-ratios. It reports timely first alarms on fault batches and alarms on normal batches, with uncertainty, negative and positive controls, alternative inputs and monitors, and sensitivity analyses.

## Repository layout

```
.
├── README.md
├── LICENSE
├── CITATION.cff               citation metadata (also read by GitHub and Zenodo)
├── requirements.txt
├── dataset_checksums.sha256   SHA-256 of the four input archives
├── reproduce.py               runs every analysis in the paper
├── analysis/                  analysis scripts (one per result family; see table below)
├── tests/                     synthetic-archive generator and smoke tests
└── tools/
    └── slim_nmr_archive.py    optional: extract the parts of the NMR archive the analysis reads
```

All scripts are run from the repository root and write to `outputs/`, which is created on demand and ignored by Git.

## Installation

Python 3.13 or 3.14.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

The input data are the open laboratory batch-distillation archives of Arweiler et al., [Zenodo release 1.1.3](https://doi.org/10.5281/zenodo.22250958). Download these four files without renaming them:

- `00_Batch_Distillation_Plant_M-202210_Timeseries_Label_Anomaly_Metadata.zip`
- `01_Batch_Distillation_Plant_M-202210_Timeseries_Sensors.zip`
- `03_Batch_Distillation_Plant_M-202210_Timeseries_Sensor_Uncertainties.zip`
- `08_Batch_Distillation_Plant_M-202210_NMR_Composition.zip`

Put them in `Batch_Distillation_v1.1.3/` in the repository root, or set the environment variable `BATCH_DISTILLATION_DATA` to the folder that holds them. Check them against the published checksums:

```
cd Batch_Distillation_v1.1.3 && sha256sum -c ../dataset_checksums.sha256     # Linux
cd Batch_Distillation_v1.1.3 && shasum -a 256 -c ../dataset_checksums.sha256  # macOS
Get-FileHash Batch_Distillation_v1.1.3/*.zip -Algorithm SHA256                # Windows PowerShell
```

The NMR archive is about 6.4 GB, mostly raw spectra. `python tools/slim_nmr_archive.py <path to 08 archive>` verifies its checksum and writes a small copy holding only the tabular and aligned composition files and the raw acquisition headers, which is all the analysis reads. Rename or move the slim copy so that it is the only `08_*.zip` file in the data folder.

## Running

```
python reproduce.py --primary-only   # Table 2 (73-run rows) and Figure 1 inputs, under an hour
python reproduce.py                  # every result in the paper; several hours on two cores
```

Single scripts can be run on their own once their inputs exist; each script's docstring states its inputs, outputs and the paper result it produces. Example:

```
python analysis/primary_replay.py Batch_Distillation_v1.1.3 outputs/primary --model logistic --delay 60
```

Calibration draws use NumPy's default generator with seed `1000 r + f` (repeat `r`, fold `f`) for every classifier family; bootstrap and permutation summaries use seed 2026.

## Scripts and paper results

| Script | Paper result |
|---|---|
| `analysis/primary_replay.py` | Table 2 (73-run rows) |
| `analysis/threshold_sweep.py` | Figure 1; Supplementary Tables S2, S5, S6 |
| `analysis/summarize_primary.py` | Table 2 intervals; Supplementary Table S7 |
| `analysis/summarize_precision.py` | Table 2 MDD; Section 3.1 sign-flip *p* values; Supplementary Table S1 |
| `analysis/sensitivity_replay.py` | Table 2 (82-run rows); Table 6 (decision grid, age caps, sensor-age predictor, closure, orthonormal log-ratios, 0 s and 300 s delays); Section 3.6 input ablation and distance benchmark; inputs to Supplementary Table S1. Also provides the shared data loader. |
| `analysis/temporal_and_split_replay.py` | Table 6 (sensor history, reshuffled folds); Section 3.6 (sensors alone) |
| `analysis/fitting_sensitivities.py` | Table 6 (early fit target, PY23 removed) |
| `analysis/locked_cohort_replay.py` | Section 3.5 (rank-2 contrast with retained fold assignments) |
| `analysis/full_refit_bootstrap.py` | Inputs to Table 3 |
| `analysis/summarize_full_refits.py` | Table 3; Section 3.2 rank-2 means; Section 3.5 equal-burden interpolation |
| `analysis/summarize_refit_limits.py` | Section 3.2 95th percentiles of refit differences; Section 4.3 operating points needed |
| `analysis/control_analyses.py` | Tables 4, 5, 7; Figure 2; Supplementary Tables S3, S4 (placebos, residual inputs, MEWMA monitors, positive control, matched burden, response windows, alarm episodes) |
| `analysis/summarize_composition_shifts.py` | Sections 2.3 and 3.4 (composition change after onset and in normal batches, in within-batch SD and short-lag noise units) |
| `analysis/audit_cohort_and_onset.py` | Table 1; Section 2.1 cohort counts; Table 6 onset shifts of ±30 s |
| `analysis/audit_alarm_categories.py` | Supplementary Table S6 counts; Supplementary Sections S3, S6 |
| `analysis/audit_measurements.py` | Section 4.2 (result availability and age); Supplementary Sections S3, S4 |
| `analysis/audit_discordance.py` | Supplementary Section S2 |
| `analysis/audit_fitting_weights.py` | Supplementary Section S4 (weight by label phase) |
| `analysis/audit_acquisition_clock.py` | Section 2.1 header offsets; Supplementary Section S5 (needs the raw acquisition headers) |
| `analysis/audit_mixture_coverage.py` | Section 4.4; Supplementary Section S5 (other mixtures) |
| `analysis/summarize_fault_groups.py` | Section 3.7; Supplementary Section S7 |
| `analysis/export_figure_data.py` | Plotted values of Figures 1 and 2 as CSV |

## Tests

The tests build small synthetic archives with the same layout as the Zenodo release and run the main scripts on them. The synthetic values carry no information about the plant.

```
python tests/test_pipeline.py      # or: python -m pytest tests
```

They check the cohort counts, that the composition features are reproduced exactly, that every placebo, residual and injected arm leaves the timing inputs unchanged, and that the scripts run end to end.

## Citation

If you use this code, please cite the paper, this code release and the dataset:

- Imran M, He Z, Zaidi FS. Do intermittent nuclear magnetic resonance (NMR) composition values improve first alarms in batch distillation? A paired replay study. Manuscript submitted to *Reliability Engineering & System Safety*.
- Code: see [CITATION.cff](CITATION.cff); the archived release has a Zenodo DOI.
- Arweiler J. et al. Batch distillation data for developing machine learning anomaly detection methods. *Scientific Data* 13, 513 (2026). https://doi.org/10.1038/s41597-026-07124-3
- Dataset: https://doi.org/10.5281/zenodo.22250958

## License

Released under the MIT License; see [LICENSE](LICENSE). The input data are distributed separately by their authors under the terms stated on Zenodo.
