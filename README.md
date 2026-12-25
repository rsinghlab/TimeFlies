# TimeFlies

TimeFlies is an aging clock for the head of *Drosophila melanogaster*. It uses the RNA profile of a single nucleus to classify the donor's age as 5, 30, 50 or 70 days.

[Read the paper and supplements](https://doi.org/10.1038/s41598-026-48613-0) · [Reading Figure 1](#reading-figure-1) · [Research revisions](#research-revisions) · [Installation](#installation) · [Try the example](#check-the-installation-without-the-atlas) · [Cite the study](#citation)

## Research revisions

We used both the original TensorFlow scripts and the later installable package in our research. The links below point to the code available at each stage.

| Stage | Start here | What to look for |
|---|---|---|
| November 2024 | [Head clock scripts](https://github.com/rsinghlab/TimeFlies/tree/412ec7b2f31408f26739ba5800aae60fbed9f74b/Code) | Training, gene filters, cell-type and sex selection, and SHAP |
| February 2025 | [CNN settings](https://github.com/rsinghlab/TimeFlies/blob/7f669bce093a8c4413abf9f40a9edb425157bace/Code/config.py) | Alternative convolution and dense layer configurations |
| July 2025 | [Manuscript revision](https://github.com/rsinghlab/TimeFlies/tree/0126dc36044da5ecdd8f738806ff274afb2a7013/Code) | The scVI preprocessing script and its companion configuration |
| September 2025 | [Installable package](https://github.com/rsinghlab/TimeFlies/tree/dd0559057a3f21c2d027b0d92d706d850b0ac7f8) | Analysis queues and age-matched training |
| October 2025 | [Cross-dataset support](https://github.com/rsinghlab/TimeFlies/tree/e4da3d3eb693f9e40faa90c2d8885128b5130a07) | Keras compatibility and evaluation across datasets |

The [v1.0.0 tag](https://github.com/rsinghlab/TimeFlies/tree/v1.0.0) captures the April 2026 package. For new studies, [Clocksmith](https://nikolaitennant.com/clocksmith/timeflies.html) provides a separate PyTorch implementation of TimeFlies and examples of testing on unseen libraries.

[Figure 4](https://www.nature.com/articles/s41598-026-48613-0/figures/4) reports overlap between age-predictive genes and genes differentially expressed in Alzheimer's disease fly models. Evaluating a clock on a different atlas is a separate analysis.

## Reading Figure 1

The [paper](https://doi.org/10.1038/s41598-026-48613-0) reports 94.62% accuracy and an F1 score of 0.9451 for the model trained across cell types. Each prediction assigns a nucleus to one of four donor age groups.

| What to check | Published analysis |
|---|---|
| Data | [Aging Fly Cell Atlas](https://doi.org/10.1126/science.adg0934), head subset, 289,981 nuclei and 15,992 genes. The labels are 5, 30, 50 and 70 days. |
| Evaluation | The Methods section describes an 80% training, 10% validation and 10% test split of individual expression profiles. Figure 1A summarizes five seeds. This measures performance on held-out nuclei. To assess transfer to a new library or study, hold out the entire library or study. |
| Model | TensorFlow 1D CNN with the full gene set. Figure 6 and Supplementary Tables 1–5 describe the architectures tested. Supplementary Figure 4 compares raw and scVI-corrected inputs. |
| Outputs | Figure 1A reports held-out accuracy and F1. Figure 1B ranks features by their contribution to predictions. A high rank alone cannot establish a causal role in aging. |

**How the package defaults differ.** At [7194478](https://github.com/rsinghlab/TimeFlies/tree/7194478a57cdca073794a6bc70b1be539384b73f), the [setup settings](https://github.com/rsinghlab/TimeFlies/blob/7194478a57cdca073794a6bc70b1be539384b73f/configs/setup.yaml#L16-L20) request 5,000 evaluation profiles for the full atlas. The [training settings](https://github.com/rsinghlab/TimeFlies/blob/7194478a57cdca073794a6bc70b1be539384b73f/configs/default.yaml#L35-L71) exclude mixed-sex profiles and reserve 20% of the remaining training data for validation. See [data splitting](https://github.com/rsinghlab/TimeFlies/blob/7194478a57cdca073794a6bc70b1be539384b73f/src/timeflies/data/setup.py#L298-L314), [model fitting](https://github.com/rsinghlab/TimeFlies/blob/7194478a57cdca073794a6bc70b1be539384b73f/src/timeflies/models/model.py#L1148-L1172) and [evaluation](https://github.com/rsinghlab/TimeFlies/blob/7194478a57cdca073794a6bc70b1be539384b73f/src/timeflies/evaluation/metrics.py#L260-L291).

The quick start trains a new model. [`timeflies evaluate`](src/timeflies/cli/commands/training.py) scores a saved model on the evaluation split. Compare its `metrics.json` with Figure 1A only after matching the evaluation design. An exact replay requires the original input version, split IDs, settings, weights and predictions for each seed. The repository does not link all of these records to the figure. Record new runs separately with the date, input checksum, split IDs, code revision and settings.

## Installation

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Work from the repository root so the package can find the three YAML configuration files. These instructions apply to the current TensorFlow package.

```bash
git clone https://github.com/rsinghlab/TimeFlies.git
cd TimeFlies
uv sync --locked --python 3.12
uv run --no-sync timeflies --help
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Alternatively, prefix commands below with `uv run --no-sync`.

Save the output of `git rev-parse HEAD` and `uv pip freeze` alongside the YAML files.

## Quick Start

### Check the installation without the atlas

From the repository root after installation, run

```bash
uv run --no-sync python examples/check_install.py
```

The example trains for one epoch on a CPU using [50 profiles and 100 genes](tests/fixtures/fruitfly_aging/tiny_head.h5ad). It copies the data and settings to a temporary directory and prints the path to the results.

The example reserves ten profiles for evaluation. Two carry the `mix` label and the default filter excludes them. The check expects eight predictions. Open `evaluation/predictions.csv` to compare `actual_age` and `predicted_age`. The four `prob_age_*` columns give the probabilities for days 5, 30, 50 and 70. The adjacent `metrics.json` summarizes the run. This small example checks the installation. Its accuracy tells you little about performance on the atlas.

### Train on your own data

```bash
# 1. Place *_original.h5ad files in data/[project]/[tissue]/
# 2. Edit configs/default.yaml

timeflies setup          # create holdout eval set, directories
timeflies train          # train model with automatic evaluation
timeflies evaluate       # evaluate on holdout set
```

### Optional scVI inputs

After `timeflies setup`, run these commands with the same project and tissue selected.

```bash
uv sync --locked --extra batch-correction
uv run --no-sync timeflies batch-correct
uv run --no-sync timeflies --batch-corrected train
uv run --no-sync timeflies --batch-corrected evaluate
```

The first TimeFlies command fits scVI on the training split. It saves the original counts and normalized expression in separate layers of `*_train_batch.h5ad` and `*_eval_batch.h5ad`. The flag selects the normalized expression layer for training and evaluation. Check for residual batch effects before interpreting results. Only the optional integration metrics need `uv pip install scib`.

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
| `timeflies --tissue head batch-correct` | Generate scVI inputs (requires `[batch-correction]` extra) |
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
