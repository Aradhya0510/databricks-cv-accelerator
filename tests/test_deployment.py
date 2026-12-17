"""Endpoint deployment against the installed Databricks SDK.

The request objects are built with the real SDK dataclasses, so a signature
change in a newer SDK fails here rather than halfway through a deploy job.
"""

from __future__ import annotations

import pytest

pytest.importorskip("databricks.sdk")

from src.serving.deployment import deploy_endpoint  # noqa: E402


class _FakeEndpoints:
    def __init__(self, exists: bool = False):
        self.exists = exists
        self.calls = []

    def create(self, name, config):
        self.calls.append(("create", name, config))
        if self.exists:
            raise RuntimeError("RESOURCE_ALREADY_EXISTS: endpoint exists")

    def update_config(self, name, served_entities):
        self.calls.append(("update_config", name, served_entities))


@pytest.fixture
def endpoints(monkeypatch):
    fake = _FakeEndpoints()
    client = type("Client", (), {"serving_endpoints": fake})
    monkeypatch.setattr("databricks.sdk.WorkspaceClient", lambda: client)
    return fake


def test_create_builds_a_valid_config(endpoints):
    result = deploy_endpoint("cv-endpoint", "main.cv.model", model_version="3")

    assert result == {"endpoint_name": "cv-endpoint", "status": "created"}
    (_, name, config), = endpoints.calls
    assert name == "cv-endpoint"
    (entity,) = config.served_entities
    assert (entity.entity_name, entity.entity_version) == ("main.cv.model", "3")
    assert entity.scale_to_zero_enabled is True


def test_an_existing_endpoint_is_updated(endpoints):
    endpoints.exists = True

    result = deploy_endpoint("cv-endpoint", "main.cv.model", model_version="4")

    assert result["status"] == "updated"
    assert endpoints.calls[-1][0] == "update_config"
    assert endpoints.calls[-1][2][0].entity_version == "4"


# ---------------------------------------------------------------------------
# wait_for_ready
# ---------------------------------------------------------------------------
#
# On a redeploy the endpoint stays READY on the *old* version while the new
# config rolls out, and stays READY on the old version if the rollout fails.
# These replay the sequences the serving API actually reports.

from types import SimpleNamespace  # noqa: E402

from databricks.sdk.service.serving import (  # noqa: E402
    EndpointStateConfigUpdate as Update,
    EndpointStateReady as Ready,
)

from src.serving import deployment  # noqa: E402


def _endpoint(ready, update, versions=("1",)):
    return SimpleNamespace(
        state=SimpleNamespace(ready=ready, config_update=update),
        config=SimpleNamespace(
            served_entities=[SimpleNamespace(entity_version=v) for v in versions]
        ),
    )


@pytest.fixture
def poll(monkeypatch):
    """Feed wait_for_ready a scripted sequence of endpoint states."""
    def _run(states, **kwargs):
        seq = iter(states)
        calls = []

        class Endpoints:
            def get(self, name):
                calls.append(name)
                return next(seq)

        client = SimpleNamespace(serving_endpoints=Endpoints())
        monkeypatch.setattr("databricks.sdk.WorkspaceClient", lambda: client)
        monkeypatch.setattr(deployment.time, "sleep", lambda s: None)
        result = deployment.wait_for_ready("ep", timeout=10**9, poll_interval=0, **kwargs)
        return result, len(calls)

    return _run


def test_first_deploy_waits_until_ready(poll):
    result, polls = poll([
        _endpoint(Ready.NOT_READY, Update.IN_PROGRESS, versions=()),
        _endpoint(Ready.NOT_READY, Update.IN_PROGRESS, versions=()),
        _endpoint(Ready.READY, Update.NOT_UPDATING, versions=("1",)),
    ])
    assert result["state"] == "READY"
    assert polls == 3


def test_redeploy_waits_for_the_rollout_not_just_ready(poll):
    """The old version answers READY throughout; the rollout must finish first."""
    result, polls = poll([
        _endpoint(Ready.READY, Update.IN_PROGRESS, versions=("1",)),
        _endpoint(Ready.READY, Update.IN_PROGRESS, versions=("1",)),
        _endpoint(Ready.READY, Update.NOT_UPDATING, versions=("2",)),
    ], expected_version="2")
    assert result["state"] == "READY"
    assert polls == 3


def test_redeploy_waits_until_the_new_version_is_served(poll):
    """Even with no update reported, the old version is not the new model."""
    _, polls = poll([
        _endpoint(Ready.READY, Update.NOT_UPDATING, versions=("1",)),
        _endpoint(Ready.READY, Update.NOT_UPDATING, versions=("2",)),
    ], expected_version="2")
    assert polls == 2


@pytest.mark.parametrize("failure", [Update.UPDATE_FAILED, Update.UPDATE_CANCELED])
def test_failed_redeploy_raises_even_though_old_version_is_ready(poll, failure):
    with pytest.raises(RuntimeError, match=failure.value):
        poll([
            _endpoint(Ready.READY, Update.IN_PROGRESS, versions=("1",)),
            _endpoint(Ready.READY, failure, versions=("1",)),
        ], expected_version="2")


def test_plain_string_states_are_accepted(poll):
    result, _ = poll([_endpoint("READY", "NOT_UPDATING")])
    assert result["state"] == "READY"


def test_times_out_when_never_ready(monkeypatch):
    client = SimpleNamespace(serving_endpoints=SimpleNamespace(
        get=lambda name: _endpoint(Ready.NOT_READY, Update.IN_PROGRESS, versions=())))
    monkeypatch.setattr("databricks.sdk.WorkspaceClient", lambda: client)
    monkeypatch.setattr(deployment.time, "sleep", lambda s: None)
    clock = iter(range(0, 10_000, 100))
    monkeypatch.setattr(deployment.time, "time", lambda: next(clock))
    with pytest.raises(TimeoutError):
        deployment.wait_for_ready("ep", timeout=500, poll_interval=0)


def test_serving_params_match_what_the_pyfuncs_read():
    """Model Serving drops request params the signature does not declare."""
    from src.serving.pyfunc import ClassificationPyFuncModel, DetectionPyFuncModel, SegmentationPyFuncModel
    from src.serving.registration import serving_params

    assert serving_params("detection") == {
        "confidence_threshold": DetectionPyFuncModel.DEFAULT_CONFIDENCE_THRESHOLD,
        "max_detections": DetectionPyFuncModel.DEFAULT_MAX_DETECTIONS,
    }
    assert serving_params("classification") == {"top_k": ClassificationPyFuncModel.DEFAULT_TOP_K}
    assert serving_params("segmentation") == {
        "max_size": SegmentationPyFuncModel.DEFAULT_MAX_SIZE,
        "output_format": SegmentationPyFuncModel.DEFAULT_OUTPUT_FORMAT,
        "confidence_threshold": SegmentationPyFuncModel.DEFAULT_CONFIDENCE_THRESHOLD,
        "uncertain_label": SegmentationPyFuncModel.DEFAULT_UNCERTAIN_LABEL,
    }


def test_detection_signature_carries_the_threshold():
    import pandas as pd
    from mlflow.models import infer_signature

    from src.serving.registration import serving_params

    signature = infer_signature(
        pd.DataFrame([{"image": "x"}]), [{"predictions": {"num_detections": 0}}],
        params=serving_params("detection"),
    )
    names = {p.name for p in signature.params.params}
    assert names == {"confidence_threshold", "max_detections"}

