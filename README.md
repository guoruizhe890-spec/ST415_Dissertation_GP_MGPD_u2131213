# Scoring-Rule Inference for Spatial Extremes

This repository contains the code, data, notebooks, and selected saved outputs
for an ST415 dissertation on spatial extreme-value modelling. The project
studies the GP-MGPD model and the Brown-Resnick model under two related
inference strategies:

1. **direct scoring-rule minimisation**, using the Energy Score (ES) and
   Variogram Score (VS); and
2. **Metropolis-Hastings (MH) sampling from a scoring-rule posterior**, where
   the usual likelihood is replaced by a generalised posterior proportional to
   `prior(theta) * exp(-lambda * total_score(theta))`.

The implementation name `GPBC` appears in older files because the GP-MGPD
sampler uses a Gaussian-process/Box-Cox construction. In this repository,
`GPBC` and the implemented GP-MGPD model refer to the same model code in
`GPBC_optimizer.py`.

## Study map

| Notebook | Model | Inference method | Main question | Saved results |
| --- | --- | --- | --- | --- |
| [`Simulation1.ipynb`](Simulation1.ipynb) | GP-MGPD | Direct minimisation / grid evaluation of `0.5 ES + 0.5 VS` | What do the one- and two-dimensional scoring-rule landscapes look like for three parameter sets? | [`outputs1/`](outputs1/) |
| [`Simulation1A_GP_MGPD_MH.ipynb`](Simulation1A_GP_MGPD_MH.ipynb) | GP-MGPD | MH for a scoring-rule posterior based on `0.5 ES + 0.5 VS` | How does posterior sampling compare with the score minima for the `(sigma_squared, length_scale)` and `(sigma, gamma)` parameter pairs? | [`outputs_gp_mgpd_mh_simulation1A_n50_m100_grid50/`](outputs_gp_mgpd_mh_simulation1A_n50_m100_grid50/) |
| [`Simulation2.ipynb`](Simulation2.ipynb) | GP-MGPD | Direct scoring-rule minimisation with Differential Evolution followed by Nelder-Mead | Does parameter-recovery variability decrease as the number of observation days increases? | Selected figures and tables in [`outputs/`](outputs/) and saved notebook output |
| [`Simulation3_GP_MGPD_vs_BrownResnick.ipynb`](Simulation3_GP_MGPD_vs_BrownResnick.ipynb) | Brown-Resnick and GP-MGPD | Direct scoring-rule minimisation and score-landscape diagnostics for Brown-Resnick model| What is the Brown-Resnick counterpart to Simulations 1 and 2. | [`outputs_brown_resnick_landscape_diagnostic_br_moderate_grid50_m100_obs50_e10_v90/`](outputs_brown_resnick_landscape_diagnostic_br_moderate_grid50_m100_obs50_e10_v90/) plus saved notebook output |
| [`Simulation3A_BrownResnick_MH.ipynb`](Simulation3A_BrownResnick_MH.ipynb) | Brown-Resnick | MH for a scoring-rule posterior based on `0.1 ES + 0.9 VS` | What posterior information is obtained for the Brown-Resnick smoothness `alpha` and range parameter? | [`outputs_brown_resnick_mh_simulation3A/`](outputs_brown_resnick_mh_simulation3A/) |

### scoring-rule minimisation versus Metropolis–Hastings

The scoring-rule-minimisation notebooks estimate parameters by finding low values of
the scoring-rule objective. The Metropolis–Hastings notebooks do **not** abandon the scoring
rule. Instead, they use the accumulated score

```text
S_n(theta) = sum_t S(theta; y_t)
```

inside a generalised Bayesian target. The resulting retained Metropolis–Hastings draws quantify
uncertainty around low-score regions, after discarding burn-in. Therefore:

- Simulation 1 and Simulation 2 are the GP-MGPD scoring-rule-minimisation studies;
- Simulation 1A is the GP-MGPD Metropolis–Hastings study;
- Simulation 3 contains the Brown-Resnick scoring-rule-minimisation; and
- Simulation 3A is the Brown-Resnick Metropolis–Hastings study.

## Real-data analyses and transformations

Two datasets are analysed with the GP-MGPD model:

| Notebook | Input data | Data description | Main saved output |
| --- | --- | --- | --- |
| [`real_data_analysis_Brazil.ipynb`](real_data_analysis_Brazil.ipynb) | [`inlandBRsimu_0001.RData`](inlandBRsimu_0001.RData) | Brazil spatial-extremes dataset used in the dissertation; 600 locations and 4,712 days in the notebook workflow | [`outputs/`](outputs/) and embedded notebook results |
| [`real_data_analysis_netherlands.ipynb`](real_data_analysis_netherlands.ipynb) | [`Section2.RData`](Section2.RData) | Netherlands 14-day temperature block maxima; 18 stations and 180 time points | [`outputs2/`](outputs2/) and embedded notebook results |

Each notebook evaluates four preprocessing choices:

1. **Log transform**: compare `log(data)` with `log(GP-MGPD + mu)`. The model
   remains on the original positive scale; the transform is used for scoring
   and diagnostics.
2. **No transform / raw scale**: a useful ablation showing the consequences of
   fitting directly on the original scale.
3. **Centered log-ratio (CLR)**: compares relative spatial composition after
   removing each day's absolute level.
4. **Additive log-ratio (ALR)**: compares each location with a fixed reference
   location.

The notebooks include marginal, quantile, variogram, spatial-pattern, and
held-out predictive diagnostics. Scores from the four transformations are
computed in different spaces and must **not** be compared as if they were on a
common numerical scale. Log transformation is the main analysis for absolute
extremes; raw, CLR, and ALR are sensitivity/ablation analyses.

## Repository structure

```text
.
|-- GPBC_optimizer.py
|-- model_comparison/
|   |-- brown_resnick.py
|   |-- experiment.py
|   |-- fitting.py
|   |-- margins.py
|   |-- models.py
|   `-- scoring.py
|-- Simulation1.ipynb
|-- Simulation1A_GP_MGPD_MH.ipynb
|-- Simulation2.ipynb
|-- Simulation3_GP_MGPD_vs_BrownResnick.ipynb
|-- Simulation3A_BrownResnick_MH.ipynb
|-- real_data_analysis_Brazil.ipynb
|-- real_data_analysis_netherlands.ipynb
|-- inlandBRsimu_0001.RData
|-- Section2.RData
|-- outputs/
|-- outputs1/
|-- outputs2/
|-- outputs_gp_mgpd_mh_simulation1A_n50_m100_grid50/
|-- outputs_brown_resnick_landscape_diagnostic_br_moderate_grid50_m100_obs50_e10_v90/
`-- outputs_brown_resnick_mh_simulation3A/
```

### Python modules

- `GPBC_optimizer.py` implements kernels, Energy/Variogram scoring functions,
  the GP-MGPD/GPBC sampler, and score-based optimisation.


## Installation

Python 3.12 is recommended. The current saved environment was verified with
Python 3.12.13.

```bash
git clone https://github.com/guoruizhe890-spec/ST415_Dissertation_GP_MGPD_u2131213.git
cd ST415_Dissertation_GP_MGPD_u2131213

python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS or Linux
source .venv/bin/activate
```

Install the tested dependencies and register an optional Jupyter kernel:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name st415-dissertation --display-name "Python (.venv) - ST415 Dissertation"
```

Open the repository root in VS Code or Jupyter and select the interpreter from
`.venv`. Relative data and output paths assume that notebooks are launched
from the repository root.

## Reproducing the results

The notebooks contain saved outputs because several score landscapes and MH
runs are computationally expensive.

### Fastest: inspect saved results

Open the notebooks and inspect their saved tables and figures. In particular,
the last dashboard cell in Simulation 1A displays all 47 final artifacts
without rerunning the simulation.

### Re-run selected analyses

Run notebook cells in order from the repository root. Fixed seeds and cached
arrays/checkpoints are used where the notebook supports them. Check the
configuration cell before starting a long run.

### Long-running or optional sections

- Simulation 1 evaluates many parameter grids.
- Simulation 1A runs six pairwise MH studies and score landscapes across three
  parameter sets.
- Simulation 3 contains optional formal cross-model and Brown-Resnick
  observation-count studies.
- Simulation 3A contains an optional higher-resolution 50 by 50 landscape.

Do not use **Run All** without first reviewing these configurations. Saved
outputs are included so that the main reported results can be inspected
without repeating the longest computations.

## Notes for GitHub users

- Output directories are intentionally versioned; they are part of the
  reproducibility record.
- Local environments, caches, checkpoints, logs, and temporary files are
  excluded by `.gitignore`.
- Some notebooks are large because they contain embedded figures. If GitHub
  cannot render a notebook preview, clone the repository and open it locally,
  or replace the GitHub URL prefix with `https://nbviewer.org/github/`.
- No notebook, output, or input file in the current repository exceeds
  GitHub's 100 MB per-file limit.

## Scope

This repository is research code accompanying an academic thesis. The
saved numerical results correspond to the configurations documented in each
notebook and its output folder. Optional high-cost experiments are clearly
marked and should be treated separately from the completed saved studies.
