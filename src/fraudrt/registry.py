"""MLflow tracking and registry: every training run is logged, and models move by alias, never by deleting."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow import MlflowClient

from fraudrt.model import FraudModel

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
MODEL_NAME = "fraud-scorer"
CHAMPION = "champion"
CHALLENGER = "challenger"


class ScorerPyfunc(mlflow.pyfunc.PythonModel):  # type: ignore[misc,name-defined]
    """Wraps FraudModel so the registry entry can be loaded with mlflow.pyfunc.load_model."""

    def load_context(self, context: Any) -> None:
        self.model = FraudModel.load(Path(context.artifacts["model_dir"]))

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> Any:
        return self.model.predict_proba(model_input)


def _flat(prefix: str, d: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(f"{prefix}{k}.", v))
        elif isinstance(v, int | float) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = float(v)
    return out


def log_and_register(
    model: FraudModel, result: dict[str, Any], tracking_uri: str, register: bool = True,
    alias: str | None = CHALLENGER, experiment: str = "fraud",
) -> dict[str, Any]:  # fmt: skip
    """Log the run (parameters, training-set definition, metrics, model files) and register a version."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run, tempfile.TemporaryDirectory() as tmp:
        sim = result["simulator"]
        mlflow.log_params({f"sim_{k}": v for k, v in sim.items()})
        mlflow.log_params({f"split_{k}": v for k, v in result["split"].items() if not isinstance(v, dict)})
        mlflow.log_params({"commit": result["commit"], "review_cost": result["review_cost"]})
        mlflow.log_metrics(_flat("", result["metrics"]))
        mlflow.log_metrics({"threshold": model.threshold, "best_iteration": result["model"]["best_iteration"]})
        model.save(Path(tmp) / "model")
        info = mlflow.pyfunc.log_model(
            name="model", python_model=ScorerPyfunc(), artifacts={"model_dir": str(Path(tmp) / "model")},
            registered_model_name=MODEL_NAME if register else None,
        )  # fmt: skip
        out: dict[str, Any] = {"run_id": run.info.run_id, "model_uri": info.model_uri}
    if register:
        client = MlflowClient()
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        latest = max(int(v.version) for v in versions)
        if alias:
            client.set_registered_model_alias(MODEL_NAME, alias, str(latest))
        out["version"] = latest
        if alias_version(tracking_uri, CHAMPION) is None:  # the very first model has nothing to be tested against
            client.set_registered_model_alias(MODEL_NAME, CHAMPION, str(latest))
            out["became_champion"] = True
    return out


def set_alias(tracking_uri: str, alias: str, version: int) -> None:
    mlflow.set_tracking_uri(tracking_uri)
    MlflowClient().set_registered_model_alias(MODEL_NAME, alias, str(version))


def alias_version(tracking_uri: str, alias: str) -> int | None:
    mlflow.set_tracking_uri(tracking_uri)
    try:
        return int(MlflowClient().get_model_version_by_alias(MODEL_NAME, alias).version)
    except Exception:
        return None


def load_registered(tracking_uri: str, alias: str, dst: Path) -> FraudModel:
    """Download the model files for an alias and load them."""
    mlflow.set_tracking_uri(tracking_uri)
    uri = f"models:/{MODEL_NAME}@{alias}"
    local = mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(dst))
    return FraudModel.load(Path(local) / "artifacts" / "model")
