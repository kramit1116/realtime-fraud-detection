"""The dashboard only references metrics that the code really exports, and provisioning files parse."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml
from prometheus_client import CollectorRegistry, generate_latest

from fraudrt.monitor import Gauges
from fraudrt.scoring import ALERTS, DECISIONS, LATE, SCORE_SECONDS  # noqa: F401  (registering the metrics)
from fraudrt.ui import FEEDBACK, LATENCY  # noqa: F401

ROOT = Path(__file__).resolve().parents[1] / "deploy"


def exported_names() -> set[str]:
    from prometheus_client import REGISTRY

    reg = CollectorRegistry()
    Gauges(reg)
    text = generate_latest(REGISTRY).decode() + generate_latest(reg).decode()
    names = set(re.findall(r"^# TYPE (\S+) ", text, flags=re.M))
    return names | {n + s for n in names for s in ("_bucket", "_count", "_sum", "_total")}


def test_dashboard_metrics_exist() -> None:
    dash = json.loads((ROOT / "grafana/dashboards/fraud.json").read_text())
    have = exported_names()
    used: set[str] = set()
    for p in dash["panels"]:
        for t in p["targets"]:
            used |= set(re.findall(r"\b((?:fraud|ui)_[a-z0-9_]+)", t["expr"]))
    assert used, "dashboard has no queries"
    assert used <= have, f"unknown metrics: {sorted(used - have)}"


def test_provisioning_files_parse_and_point_at_the_same_datasource() -> None:
    ds = yaml.safe_load((ROOT / "grafana/provisioning/datasources/prometheus.yml").read_text())
    dash = json.loads((ROOT / "grafana/dashboards/fraud.json").read_text())
    uid = ds["datasources"][0]["uid"]
    assert all(p["datasource"]["uid"] == uid for p in dash["panels"])
    prov = yaml.safe_load((ROOT / "grafana/provisioning/dashboards/fraud.yml").read_text())
    assert prov["providers"][0]["options"]["path"] == "/var/lib/grafana/dashboards"
    prom = yaml.safe_load((ROOT / "prometheus.yml").read_text())
    assert {j["job_name"] for j in prom["scrape_configs"]} == {"processor", "monitor", "ui"}


def test_compose_commands_point_at_real_modules_and_flags() -> None:
    import importlib
    import subprocess
    import sys

    compose = yaml.safe_load((ROOT.parent / "docker-compose.yml").read_text())
    for name, svc in compose["services"].items():
        cmd = svc.get("command")
        if not isinstance(cmd, str) or "-m fraudrt." not in cmd:
            continue
        words = cmd.split()
        module = words[words.index("-m") + 1]
        importlib.import_module(module)
        flags = [w for w in words if w.startswith("--")]
        if not flags:
            continue
        help_text = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True, text=True, check=True)
        for flag in flags:
            assert flag in help_text.stdout, f"{name}: {module} has no {flag}"


def test_compose_wires_mlflow_into_the_trainer_and_keeps_the_simulator_restartable() -> None:
    """Finding 5 and 2 of review 1: MLflow is used by the stack, and a second start is harmless."""
    compose = yaml.safe_load((ROOT.parent / "docker-compose.yml").read_text())["services"]
    trainer = compose["trainer"]
    assert "--mlflow-uri http://mlflow:5000" in trainer["command"]
    assert trainer["depends_on"]["mlflow"]["condition"] == "service_healthy"
    assert "healthcheck" in compose["mlflow"]
    assert "mlflow-artifacts:/" in compose["mlflow"]["command"]  # clients upload through the server
    assert compose["simulator"].get("restart", "no") == "no"
    ci = (ROOT.parent / ".github/workflows/ci.yml").read_text()
    assert "alias=champion" in ci and "nothing to publish" in ci
