"""Versioned configuration for the PathoTrust v3 production service.

A single YAML file pins everything the service needs: model id,
artifact paths + sha256 hashes, temperature, thresholds, conformal
parameters, NN-search mode, drift/class/review monitor thresholds,
and the log location. Artifact files resolve from Hugging Face
(repo `abdo7800/pathotrust-v3`, subfolder `production/artifacts`)
unless a local copy sits next to the config or
$PATHOTRUST_ARTIFACTS_DIR points at one -- see _resolve_artifact.

The loader FAILS LOUDLY (raises ProductionConfigError) on:
  * missing file / unparsable YAML / missing required key,
  * config_version != 1,
  * model_id mismatch with the artifact manifest,
  * artifact file missing, or sha256 mismatch with the pinned hash,
  * any pinned numeric value (temperature, thresholds, qhat, monitor
    thresholds) disagreeing with the manifest.

This makes a silent config/artifact skew impossible: a deployment
cannot start serving with a different model or thresholds than the
ones recorded in the manifest.
"""
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

CONFIG_VERSION = 1

# Hugging Face source for the versioned artifact. Each artifact file
# is resolved in this order (paths only -- no model logic changes):
#   1. an absolute path written in the config (explicit; used by tests),
#   2. $PATHOTRUST_ARTIFACTS_DIR/<filename> when the env var is set
#      (local override for offline/dev use; a missing file fails loudly),
#   3. the file next to config.yaml (local checkout / this VM),
#   4. a download from the public HF repo below (into the HF cache).
# A failed download with no local copy raises ProductionConfigError --
# the service never starts with a missing or wrong artifact. The
# sha256 checks below still run on whatever file is resolved, so a
# wrong or corrupted download cannot pass silently.
HF_REPO_ID = "abdo7800/pathotrust-v3"
HF_SUBFOLDER = "production/artifacts"
ARTIFACTS_ENV_VAR = "PATHOTRUST_ARTIFACTS_DIR"


def _download_from_hf(filename, repo_id=HF_REPO_ID, subfolder=HF_SUBFOLDER):
    """Download one artifact file from the HF repo (public, no auth)."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=repo_id,
                           filename=f"{subfolder}/{filename}",
                           repo_type="model")


def _resolve_artifact(raw_value, base, name,
                      repo_id=HF_REPO_ID, subfolder=HF_SUBFOLDER):
    """Resolve one artifact file to a local path (see order above)."""
    p = Path(raw_value)
    if p.is_absolute():
        return p
    override = os.environ.get(ARTIFACTS_ENV_VAR)
    if override:
        cand = Path(override) / p.name
        if cand.exists():
            return cand
        raise ProductionConfigError(
            f"{ARTIFACTS_ENV_VAR} is set to {override!r} but the {name} "
            f"artifact is missing there: {cand}")
    local = base / p
    if local.exists():
        return local
    try:
        downloaded = _download_from_hf(p.name, repo_id, subfolder)
    except Exception as exc:
        raise ProductionConfigError(
            f"could not fetch the {name} artifact {p.name!r} from "
            f"Hugging Face repo {repo_id!r} and no local copy exists "
            f"(checked {local}); set {ARTIFACTS_ENV_VAR} to a local "
            f"artifacts directory or check network access: {exc}") from exc
    return Path(downloaded)

REQUIRED_KEYS = (
    "config_version", "model_id", "artifact_dir", "heads_file",
    "refs_file", "manifest_file", "heads_sha256", "refs_sha256",
    "temperature", "thresholds", "conformal", "nn_search",
    "drift_monitor", "class_distribution_monitor", "review_rate_monitor",
    "log_file",
)
THRESHOLD_KEYS = ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")


class ProductionConfigError(RuntimeError):
    """Raised when the config is missing, malformed, or inconsistent
    with the artifact manifest. Startup must abort on this error."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Config:
    path: Path
    raw: dict
    config_version: int
    model_id: str
    base_dir: Path                      # directory holding config.yaml
    heads_path: Path
    refs_path: Path
    manifest_path: Path
    manifest: dict
    temperature: float
    thresholds: dict
    conformal: dict
    nn_search: dict
    drift_monitor: dict
    class_distribution_monitor: dict
    review_rate_monitor: dict
    log_path: Path
    notes: list = field(default_factory=list)

    @property
    def classes(self):
        return self.manifest["recipe"]["classes"]


def load_config(config_path):
    """Load + validate config.yaml against its artifact manifest."""
    path = Path(config_path)
    if not path.exists():
        raise ProductionConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ProductionConfigError(f"config YAML unparsable: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProductionConfigError("config YAML must be a mapping")
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise ProductionConfigError(f"config missing required keys: {missing}")
    if not isinstance(raw["thresholds"], dict):
        raise ProductionConfigError("config thresholds must be a mapping")
    missing_thr = [k for k in THRESHOLD_KEYS if k not in raw["thresholds"]]
    if missing_thr:
        raise ProductionConfigError(
            f"config thresholds missing keys: {missing_thr}")
    if raw["config_version"] != CONFIG_VERSION:
        raise ProductionConfigError(
            f"config_version {raw['config_version']!r} != supported "
            f"{CONFIG_VERSION}; refusing to serve with an unknown config "
            f"schema")
    base = path.resolve().parent
    repo_id = raw.get("hf_repo_id", HF_REPO_ID)
    subfolder = raw.get("hf_subfolder", HF_SUBFOLDER)
    heads = _resolve_artifact(raw["heads_file"], base, "heads",
                              repo_id, subfolder)
    refs = _resolve_artifact(raw["refs_file"], base, "refs",
                             repo_id, subfolder)
    manifest_p = _resolve_artifact(raw["manifest_file"], base, "manifest",
                                   repo_id, subfolder)
    for p, name in ((heads, "heads"), (refs, "refs"), (manifest_p, "manifest")):
        if not p.exists():
            raise ProductionConfigError(f"{name} artifact missing: {p}")
    if sha256(heads) != raw["heads_sha256"]:
        raise ProductionConfigError(
            "heads.joblib sha256 mismatch with config: artifact was "
            "replaced or corrupted after the config was written")
    if sha256(refs) != raw["refs_sha256"]:
        raise ProductionConfigError(
            "refs.npz sha256 mismatch with config: artifact was replaced "
            "or corrupted after the config was written")
    try:
        manifest = json.loads(manifest_p.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        raise ProductionConfigError(f"manifest unreadable: {exc}") from exc
    if manifest.get("model_id") != raw["model_id"]:
        raise ProductionConfigError(
            f"model_id mismatch: config {raw['model_id']!r} vs manifest "
            f"{manifest.get('model_id')!r}")
    if manifest.get("config_version") != CONFIG_VERSION:
        raise ProductionConfigError(
            f"manifest config_version {manifest.get('config_version')!r} "
            f"!= {CONFIG_VERSION}")
    if manifest["artifacts"]["heads_sha256"] != raw["heads_sha256"]:
        raise ProductionConfigError(
            "heads sha256 in manifest disagrees with config")
    if manifest["artifacts"]["refs_sha256"] != raw["refs_sha256"]:
        raise ProductionConfigError(
            "refs sha256 in manifest disagrees with config")
    # Pinned numerics must agree exactly with the manifest (same JSON
    # dump round-trip, so exact equality is the right check).
    if float(raw["temperature"]) != float(manifest["temperature"]):
        raise ProductionConfigError("temperature disagrees with manifest")
    for k in THRESHOLD_KEYS:
        if float(raw["thresholds"][k]) != float(manifest["thresholds"][k]):
            raise ProductionConfigError(
                f"threshold {k} disagrees with manifest")
    conf_m = manifest["conformal"]
    conf_c = raw["conformal"]
    if (conf_c["method"] != conf_m["method"]
            or float(conf_c["alpha"]) != float(conf_m["alpha"])
            or float(conf_c["qhat"]) != float(conf_m["qhat"])):
        raise ProductionConfigError("conformal parameters disagree with manifest")
    if raw["nn_search"]["mode"] not in ("exact", "hnsw"):
        raise ProductionConfigError(
            f"nn_search mode {raw['nn_search']['mode']!r} unknown; "
            f"expected 'exact' or 'hnsw'")
    return Config(
        path=path, raw=raw, config_version=CONFIG_VERSION,
        model_id=raw["model_id"], base_dir=base,
        heads_path=heads, refs_path=refs, manifest_path=manifest_p,
        manifest=manifest, temperature=float(raw["temperature"]),
        thresholds={k: float(raw["thresholds"][k]) for k in THRESHOLD_KEYS},
        conformal=dict(conf_c), nn_search=dict(raw["nn_search"]),
        drift_monitor=dict(raw["drift_monitor"]),
        class_distribution_monitor=dict(raw["class_distribution_monitor"]),
        review_rate_monitor=dict(raw["review_rate_monitor"]),
        log_path=base / raw["log_file"],
        notes=list(raw.get("notes", [])))


DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"
