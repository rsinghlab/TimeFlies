"""Checks for the scVI data path that don't need a trained scVI model."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from anndata import AnnData

from timeflies.cli import commands
from timeflies.cli.parser import create_main_parser
from timeflies.core import active_config
from timeflies.data.loaders import DataLoader
from timeflies.data.preprocessing.batch_correction import BatchCorrector
from timeflies.data.preprocessing.data_processor import DataPreprocessor


@pytest.mark.parametrize("command", ["train", "evaluate"])
@pytest.mark.parametrize(
    "enabled,flags,expected",
    [(False, [], False), (False, ["--batch-corrected"], True), (True, [], True)],
)
def test_scvi_flag(monkeypatch, command, enabled, flags, expected):
    option = SimpleNamespace(enabled=enabled)
    config = SimpleNamespace(data=SimpleNamespace(batch_correction=option))
    monkeypatch.setattr(active_config, "get_config_for_active_project", lambda: config)
    handler = Mock(return_value=0)
    monkeypatch.setattr(commands, f"{command}_command", handler)
    args = create_main_parser().parse_args([*flags, command])
    assert commands.execute_command(args)
    handler.assert_called_once_with(args, config)
    assert option.enabled is expected


@pytest.fixture
def corrector(tmp_path):
    # Exercise the real file handling without importing the optional training stack.
    obj = BatchCorrector.__new__(BatchCorrector)
    obj.tissue = "head"
    obj.base_dir = tmp_path
    obj.scvi_normalized_key = "normalized"
    return obj


def test_output_names_match_loader(corrector, tmp_path):
    loader = DataLoader.__new__(DataLoader)
    loader.Data_dir = tmp_path
    loader.config = SimpleNamespace(
        project="fruitfly_aging", data=SimpleNamespace(tissue="head")
    )
    loader._prepare_paths()
    raw = []
    for split, value in (("train", 1), ("eval", 2)):
        adata = AnnData(np.array([[value]], dtype=float))
        adata.write_h5ad(tmp_path / f"drosophila_head_aging_{split}.h5ad")
        adata.layers["normalized"] = adata.X / 10
        raw.append(adata)
    corrector.save_results(*raw)
    for value, saved in enumerate(loader.load_corrected_data(), start=1):
        assert DataPreprocessor._scvi_input(saved).X.item() == pytest.approx(value / 10)
        assert saved.X.item() == value


def test_reject_unpaired_splits(corrector, tmp_path):
    (tmp_path / "fly_head_first_train.h5ad").touch()
    (tmp_path / "fly_head_second_eval.h5ad").touch()
    with pytest.raises(FileNotFoundError, match="first_eval"):
        corrector._find_split_files()
    (tmp_path / "fly_head_second_train.h5ad").touch()
    with pytest.raises(ValueError, match="Multiple training splits"):
        corrector._find_split_files()


def test_missing_scvi_layer_never_substitutes_counts():
    raw = AnnData(np.ones((2, 3)))
    with pytest.raises(ValueError, match="scvi_normalized"):
        DataPreprocessor._scvi_input(raw)


def test_scib_is_optional_until_metrics_are_requested(corrector, monkeypatch):
    monkeypatch.setitem(sys.modules, "scib", None)
    monkeypatch.setitem(sys.modules, "scib.metrics", None)
    with pytest.raises(ImportError, match="uv pip install scib"):
        corrector._compute_metrics(None, None)
