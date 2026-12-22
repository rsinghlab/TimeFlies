# TimeFlies

TimeFlies is an aging clock for the head of *Drosophila melanogaster*. It uses the RNA profile of a single nucleus to classify the donor's age as 5, 30, 50 or 70 days.

[Read the paper and supplements](https://doi.org/10.1038/s41598-026-48613-0) · [Find a research revision](#research-revisions) · [Install the package](#installation) · [Cite the study](#citation)

## Research revisions

The research began with TensorFlow scripts and continued with the installable TimeFlies package. Both were used in experiments. The table links to the code available at each stage. Individual runs also depended on the input matrix, split, settings and software environment.

| Stage | Start here | What to look for |
|---|---|---|
| November 2024 | [Head clock scripts](https://github.com/rsinghlab/TimeFlies/tree/412ec7b2f31408f26739ba5800aae60fbed9f74b/Code) | Training, gene filters, cell-type and sex selection, and SHAP |
| February 2025 | [CNN settings](https://github.com/rsinghlab/TimeFlies/blob/7f669bce093a8c4413abf9f40a9edb425157bace/Code/config.py) | Alternative convolution and dense layer configurations |
| July 2025 | [Manuscript revision](https://github.com/rsinghlab/TimeFlies/tree/0126dc36044da5ecdd8f738806ff274afb2a7013/Code) | The scVI preprocessing script and its companion configuration |
| September 2025 | [Installable package](https://github.com/rsinghlab/TimeFlies/tree/dd0559057a3f21c2d027b0d92d706d850b0ac7f8) | Analysis queues and age-matched training |
| October 2025 | [Cross-dataset support](https://github.com/rsinghlab/TimeFlies/tree/e4da3d3eb693f9e40faa90c2d8885128b5130a07) | Keras compatibility and evaluation across datasets |

Use the historical snapshots to inspect the methods. For an exact replay, match the revision to a saved configuration, training and evaluation records, and dataset identifiers. The `v1.0.0` tag captures the April 2026 package. The current package defaults alone cannot establish which run produced a paper figure.

[Figure 4](https://www.nature.com/articles/s41598-026-48613-0/figures/4) reports overlap between age-predictive genes and genes differentially expressed in Alzheimer's disease fly models. Evaluating a clock on a different atlas is a separate analysis.

## Installation

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Work from the repository root so the package can find the three YAML configuration files. These instructions apply to the current TensorFlow package.

```bash
git clone https://github.com/rsinghlab/TimeFlies.git
cd TimeFlies
uv venv --python 3.12
uv pip install -e .
uv run --no-sync timeflies --help
```

For scVI batch correction, install `uv pip install -e ".[batch-correction]"` in the same environment. Activate with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Alternatively, prefix commands below with `uv run --no-sync`.

Save the output of `git rev-parse HEAD` and `uv pip freeze` with your input identifiers and copies of the YAML files when starting a study.

## Quick Start

### Command line

```bash
# 1. Place *_original.h5ad files in data/[project]/[tissue]/
# 2. Edit configs/default.yaml

timeflies setup          # create holdout eval set, directories
timeflies train          # train model with automatic evaluation
timeflies evaluate       # evaluate on holdout set
```

### Python

```python
import timeflies

results = timeflies.train()                    # uses configs/default.yaml
results = timeflies.train("my_config.yaml")    # custom config
metrics = timeflies.evaluate()
adata   = timeflies.load_data("data/cells.h5ad")
```

All CLI commands are available as Python functions: `setup()`, `train()`, `evaluate()`, `eda()`, `analyze()`, `split()`, `batch_correct()`, `tune()`, `queue()`.

## CLI Reference

| Command | Description |
|---------|-------------|
| `timeflies setup` | Split data and create directories |
| `timeflies train` | Train model (includes automatic evaluation) |
| `timeflies evaluate` | Evaluate trained model on test set |
| `timeflies analyze` | Run project-specific analysis scripts |
| `timeflies eda` | Exploratory data analysis |
| `timeflies split` | Create train/eval data splits only |
| `timeflies batch-correct` | Apply scVI batch correction (requires `[batch-correction]` extra) |
| `timeflies tune` | Hyperparameter optimization (grid, random, or Bayesian) |
| `timeflies queue` | Sequential multi-model training |
| `timeflies test` | Run test suite |
| `timeflies create-test-data` | Generate test fixtures |

Global flags: `--verbose`, `--batch-corrected`, `--tissue`, `--model`, `--target`, `--project`

## Configuration

All settings live in `configs/`:

| File | Purpose |
|------|---------|
| `default.yaml` | Project, model, data paths, and training hyperparameters |
| `setup.yaml` | Holdout evaluation set, sampling, and directory creation |
| `batch_correction.yaml` | scVI batch correction settings |

Example configs for hyperparameter tuning and model queues are in `examples/`.

## Data Format

TimeFlies expects [AnnData](https://anndata.readthedocs.io/) `.h5ad` files:

```
data/
  fruitfly_aging/
    head/
      drosophila_head_aging_original.h5ad    # raw input
      drosophila_head_aging_train.h5ad       # created by timeflies setup
      drosophila_head_aging_eval.h5ad        # created by timeflies setup
```

The AFCA dataset used in the paper contains 289,981 cells across 15,992 genes with four age classes (Day 5, 30, 50, 70). The model uses the entire transcriptome without feature selection.

## Models

The primary model is a 1D CNN classifying donor age from genome-wide expression profiles. Benchmarking models are also provided: XGBoost, Random Forest, MLP, and Logistic Regression. SHAP values (GradientExplainer) are available for interpretability.

## Citation

If you use TimeFlies in your research, please cite the paper by Nikolai Tennant, Ananya Pavuluri, Gunjan Singh, Kaitlyn Cortez, Kate O'Connor-Giles, Erica Larschan and Ritambhara Singh.

```bibtex
@article{tennant2026timeflies,
  title     = {An {snRNA}-seq aging clock for the fruit fly head sheds light
               on sex-biased aging},
  author    = {Tennant, Nikolai and Pavuluri, Ananya and Singh, Gunjan and
               Cortez, Kaitlyn and O'Connor-Giles, Kate and Larschan, Erica and
               Singh, Ritambhara},
  journal   = {Scientific Reports},
  year      = {2026},
  month     = apr,
  doi       = {10.1038/s41598-026-48613-0},
  url       = {https://doi.org/10.1038/s41598-026-48613-0}
}
```

## License

The TimeFlies software is available under the [BSD 3-Clause License](LICENSE). The article and source datasets have their own terms.
