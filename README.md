# ST415 Dissertation Code Repository

This repository contains the code, input data files, and saved outputs for my ST415 dissertation analysis.

## Repository structure

- `GPBC_optimizer.py`: Core model and optimisation functions used by the notebooks.
- `Simulation1.ipynb`: Simulation 1 analysis.
- `Simulation2.ipynb`: Simulation 2 analysis.
- `real_data_analysis_Brazil.ipynb`: Real data analysis for the Brazil dataset.
- `real_data_analysis_netherlands.ipynb`: Real data analysis for the Netherlands dataset.
- `inlandBRsimu_0001.RData`: Input data file used in the analysis.
- `Section2.RData`: Input data file used in the analysis.
- `outputs/`: Saved outputs from the Brazil real data analysis and Simulation 2.
- `outputs1/`: Saved outputs from Simulation 1.
- `outputs2/`: Saved outputs from the Netherlands real data analysis.

## Notes on saved outputs

Some notebooks take a long time to run. Therefore, the main output files have already been saved in the repository.

The saved outputs are included so that the results can be inspected without rerunning every notebook.

## How to use this repository

1. Clone or download the repository.
2. Open the notebooks using Jupyter Notebook, JupyterLab, or VS Code.
3. Make sure the required Python packages are installed.
4. Inspect the saved outputs directly, or rerun the notebooks if full reproduction is needed.

## Main Python packages

The analysis uses the following main packages:

- numpy
- scipy
- pandas
- matplotlib
- tqdm
- torch

## Output folder guide

- `outputs/`: Brazil real data analysis and Simulation 2 outputs.
- `outputs1/`: Simulation 1 outputs.
- `outputs2/`: Netherlands real data analysis outputs.