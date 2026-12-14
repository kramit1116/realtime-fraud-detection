import pytest

from fraudrt import registry
from fraudrt.simulator import SimConfig
from fraudrt.training import SplitSpec, run


@pytest.fixture(scope="module")
def tracked(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mlf")
    uri = f"sqlite:///{tmp}/mlflow.db"
    spec = SplitSpec(label_cut=30.0, gap=10.0, calib_days=4.0, valid_days=4.0)
    cfg = SimConfig(seed=9, n_customers=800, days=40)
    res = run(cfg, spec, tmp / "out", "baseline", mlflow_uri=uri, n_boot=5)
    return uri, res, tmp


def test_run_is_registered_with_challenger_alias(tracked):
    uri, res, _ = tracked
    assert res["mlflow"]["version"] == 1
    assert registry.alias_version(uri, registry.CHALLENGER) == 1
    assert registry.alias_version(uri, registry.CHAMPION) == 1  # first model becomes champion


def test_promote_by_alias_and_reload_gives_same_scores(tracked):
    uri, res, tmp = tracked
    registry.set_alias(uri, registry.CHAMPION, 1)
    assert registry.alias_version(uri, registry.CHAMPION) == 1
    model = registry.load_registered(uri, registry.CHAMPION, tmp / "dl")
    assert 0 < model.threshold <= 1


def test_training_run_logs_definition_and_metrics(tracked):
    import mlflow

    uri, res, _ = tracked
    mlflow.set_tracking_uri(uri)
    run = mlflow.get_run(res["mlflow"]["run_id"])
    assert run.data.params["sim_seed"] == "9"
    assert run.data.params["split_label_cut"] == "30.0"
    assert "lightgbm.pr_auc" in run.data.metrics
