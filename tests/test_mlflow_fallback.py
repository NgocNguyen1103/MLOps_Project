import mlflow
import requests
from omegaconf import OmegaConf

from src.common import configure_mlflow


def test_unreachable_server_uses_local_tracking(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise requests.ConnectionError('server unavailable')

    monkeypatch.setattr(requests, 'get', fail)
    local = str(tmp_path / 'mlruns')
    cfg = OmegaConf.create({'mlflow': {'tracking_uri': 'http://127.0.0.1:1',
        'fallback_uri': local, 'health_timeout_seconds': 1, 'experiment_name': 'test-fallback'}})
    assert configure_mlflow(cfg) == local
    with mlflow.start_run():
        mlflow.log_metric('accuracy', 0.5)
    assert mlflow.get_experiment_by_name('test-fallback') is not None


def test_local_tracking_does_not_contact_server(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError('local tracking should not check HTTP')

    monkeypatch.setattr(requests, 'get', fail)
    local = str(tmp_path / 'mlruns')
    cfg = OmegaConf.create({'mlflow': {'tracking_uri': local, 'fallback_uri': local,
        'health_timeout_seconds': 1, 'experiment_name': 'test-local'}})
    assert configure_mlflow(cfg) == local
