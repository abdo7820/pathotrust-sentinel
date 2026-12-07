"""Config loader tests: valid config loads; any skew fails loudly."""
import copy
import json
from pathlib import Path

import pytest
import yaml

from production.config import (CONFIG_VERSION, ProductionConfigError,
                               load_config)

PROD = Path(__file__).resolve().parent.parent


def _write_tmp_config(tmp_path, mutate=None):
    """Copy the real config to tmp_path with absolute artifact paths,
    optionally mutating one value. Returns the tmp config path."""
    raw = yaml.safe_load((PROD / "config.yaml").read_text())
    raw["heads_file"] = str(PROD / "artifacts" / "heads.joblib")
    raw["refs_file"] = str(PROD / "artifacts" / "refs.npz")
    raw["manifest_file"] = str(PROD / "artifacts" / "manifest.json")
    raw["log_file"] = str(tmp_path / "predictions.jsonl")
    if mutate:
        mutate(raw)
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(raw, sort_keys=False))
    return p


def test_load_valid_config():
    cfg = load_config(PROD / "config.yaml")
    assert cfg.model_id == cfg.manifest["model_id"]
    assert cfg.config_version == CONFIG_VERSION
    assert cfg.temperature == cfg.manifest["temperature"]
    for k, v in cfg.thresholds.items():
        assert v == cfg.manifest["thresholds"][k]
    assert cfg.conformal["qhat"] == cfg.manifest["conformal"]["qhat"]
    assert cfg.nn_search["mode"] in ("exact", "hnsw")
    assert len(cfg.classes) == 9


def test_threshold_tamper_fails(tmp_path):
    p = _write_tmp_config(tmp_path,
                          mutate=lambda r: r["thresholds"].__setitem__(
                              "knn", r["thresholds"]["knn"] + 0.001))
    with pytest.raises(ProductionConfigError, match="threshold knn"):
        load_config(p)


def test_heads_hash_tamper_fails(tmp_path):
    p = _write_tmp_config(
        tmp_path, mutate=lambda r: r.__setitem__("heads_sha256", "0" * 64))
    with pytest.raises(ProductionConfigError, match="sha256"):
        load_config(p)


def test_model_id_tamper_fails(tmp_path):
    p = _write_tmp_config(tmp_path,
                          mutate=lambda r: r.__setitem__(
                              "model_id", "pathotrust-v3-production-9.9.9"))
    with pytest.raises(ProductionConfigError, match="model_id mismatch"):
        load_config(p)


def test_version_tamper_fails(tmp_path):
    p = _write_tmp_config(tmp_path,
                          mutate=lambda r: r.__setitem__("config_version", 99))
    with pytest.raises(ProductionConfigError, match="config_version"):
        load_config(p)


def test_missing_file_fails(tmp_path):
    with pytest.raises(ProductionConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_missing_key_fails(tmp_path):
    raw = yaml.safe_load((PROD / "config.yaml").read_text())
    raw.pop("temperature")
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ProductionConfigError, match="missing required keys"):
        load_config(p)


def test_manifest_agrees_with_config():
    cfg = load_config(PROD / "config.yaml")
    man = json.loads((PROD / "artifacts" / "manifest.json").read_text())
    assert man["model_id"] == cfg.model_id
    assert man["temperature"] == cfg.temperature
    assert man["conformal"]["qhat"] == cfg.conformal["qhat"]


def _write_tmp_config_relative(tmp_path, mutate=None):
    """Copy the real config to tmp_path, keeping RELATIVE artifact
    paths (so nothing resolves next to the config) and a tmp log."""
    raw = yaml.safe_load((PROD / "config.yaml").read_text())
    raw["log_file"] = str(tmp_path / "predictions.jsonl")
    if mutate:
        mutate(raw)
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(raw, sort_keys=False))
    return p


def test_env_override_uses_local_artifacts_dir(tmp_path, monkeypatch):
    p = _write_tmp_config_relative(tmp_path)
    monkeypatch.setenv("PATHOTRUST_ARTIFACTS_DIR",
                       str(PROD / "artifacts"))
    cfg = load_config(p)
    assert cfg.heads_path == PROD / "artifacts" / "heads.joblib"
    assert cfg.refs_path == PROD / "artifacts" / "refs.npz"
    assert cfg.manifest_path == PROD / "artifacts" / "manifest.json"
    assert cfg.model_id == "pathotrust-v3-production-1.0.0"


def test_env_override_missing_file_fails_loudly(tmp_path, monkeypatch):
    p = _write_tmp_config_relative(tmp_path)
    monkeypatch.setenv("PATHOTRUST_ARTIFACTS_DIR", str(tmp_path / "empty"))
    with pytest.raises(ProductionConfigError,
                       match="PATHOTRUST_ARTIFACTS_DIR"):
        load_config(p)


def test_hf_download_fallback(monkeypatch, tmp_path):
    """No local copy -> download from HF (mocked here, no network)."""
    p = _write_tmp_config_relative(tmp_path)
    monkeypatch.delenv("PATHOTRUST_ARTIFACTS_DIR", raising=False)
    real = {"heads.joblib": PROD / "artifacts" / "heads.joblib",
            "refs.npz": PROD / "artifacts" / "refs.npz",
            "manifest.json": PROD / "artifacts" / "manifest.json"}
    calls = []

    def fake_download(filename, repo_id=None, subfolder=None):
        calls.append((filename, repo_id, subfolder))
        return str(real[filename])

    monkeypatch.setattr("production.config._download_from_hf", fake_download)
    cfg = load_config(p)
    assert cfg.model_id == "pathotrust-v3-production-1.0.0"
    assert {c[0] for c in calls} == {"heads.joblib", "refs.npz",
                                     "manifest.json"}
    assert all(c[1] == "abdo7800/pathotrust-v3" for c in calls)
    assert all(c[2] == "production/artifacts" for c in calls)


def test_hf_download_failure_fails_loudly(monkeypatch, tmp_path):
    p = _write_tmp_config_relative(tmp_path)
    monkeypatch.delenv("PATHOTRUST_ARTIFACTS_DIR", raising=False)

    def boom(filename, repo_id=None, subfolder=None):
        raise RuntimeError("network down")

    monkeypatch.setattr("production.config._download_from_hf", boom)
    with pytest.raises(ProductionConfigError, match="Hugging Face"):
        load_config(p)
