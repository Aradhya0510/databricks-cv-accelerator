"""Endpoint deployment: create, wait, test."""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, Optional


def deploy_endpoint(
    endpoint_name: str,
    registered_model_name: str,
    model_version: str = "1",
    workload_size: str = "Small",
    scale_to_zero: bool = True,
) -> Dict[str, Any]:
    """Create or update a Databricks Model Serving endpoint.

    Uses the Databricks SDK (``databricks.sdk.WorkspaceClient``).
    """
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import (
        EndpointCoreConfigInput,
        ServedEntityInput,
    )

    w = WorkspaceClient()

    served_entity = ServedEntityInput(
        entity_name=registered_model_name,
        entity_version=model_version,
        workload_size=workload_size,
        scale_to_zero_enabled=scale_to_zero,
    )

    # ``name`` is a required argument in the Databricks SDK that ships with
    # the AI Runtime environments; older releases accept it as optional.
    config = EndpointCoreConfigInput(name=endpoint_name, served_entities=[served_entity])

    # Try to create; if already exists, update
    try:
        endpoint = w.serving_endpoints.create(
            name=endpoint_name,
            config=config,
        )
        status = "created"
    except Exception as e:
        if "already exists" in str(e).lower() or "RESOURCE_ALREADY_EXISTS" in str(e):
            endpoint = w.serving_endpoints.update_config(
                name=endpoint_name,
                served_entities=[served_entity],
            )
            status = "updated"
        else:
            raise

    print(f"Endpoint '{endpoint_name}' {status}.")
    return {"endpoint_name": endpoint_name, "status": status}


# Terminal states of ``state.config_update``.  After a failed update the
# endpoint keeps serving its *previous* config, so ``state.ready`` stays READY —
# which is why these have to be checked before readiness, not after.
_FAILED_UPDATES = {"UPDATE_FAILED", "UPDATE_CANCELED"}


def _state_name(value: Any) -> Optional[str]:
    """The name of an SDK state, which may arrive as an Enum or a plain string."""
    return getattr(value, "value", value)


def _served_versions(endpoint: Any) -> set:
    """Model versions the endpoint's active config is serving."""
    config = getattr(endpoint, "config", None)
    entities = getattr(config, "served_entities", None) or []
    return {str(e.entity_version) for e in entities if getattr(e, "entity_version", None)}


def wait_for_ready(
    endpoint_name: str,
    timeout: int = 1800,
    poll_interval: int = 30,
    expected_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Poll until the endpoint serves the requested config, or fail.

    ``state.ready`` alone is not enough.  On a *redeploy* — the normal case
    for a retraining pipeline — the endpoint stays READY on the old version
    while ``config_update`` is IN_PROGRESS, and stays READY on the old version
    if the update fails.  Returning on READY reported success before the new
    model was live, and never noticed a failed rollout.

    Args:
        endpoint_name: The serving endpoint to watch.
        timeout: Seconds to wait before giving up.
        poll_interval: Seconds between polls.
        expected_version: The model version just deployed.  When given, the
            endpoint only counts as ready once that version is being served.

    Raises:
        RuntimeError: The config update failed or was cancelled.
        TimeoutError: The endpoint did not become ready in time.
    """
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    start = time.time()

    while time.time() - start < timeout:
        endpoint = w.serving_endpoints.get(endpoint_name)
        state = endpoint.state
        ready = _state_name(state.ready) if state else None
        config_update = _state_name(state.config_update) if state else None

        if config_update in _FAILED_UPDATES:
            raise RuntimeError(
                f"Endpoint '{endpoint_name}' config update ended in "
                f"{config_update}; it is still serving its previous config. "
                f"The served entity events and service logs hold the cause."
            )

        serving_expected = (
            expected_version is None
            or str(expected_version) in _served_versions(endpoint)
        )
        if ready == "READY" and config_update != "IN_PROGRESS" and serving_expected:
            print(f"Endpoint '{endpoint_name}' is READY.")
            return {"endpoint_name": endpoint_name, "state": "READY"}

        print(
            f"Endpoint state: ready={ready}, config_update={config_update}, "
            f"serving={sorted(_served_versions(endpoint)) or '?'} "
            f"— waiting {poll_interval}s..."
        )
        time.sleep(poll_interval)

    raise TimeoutError(
        f"Endpoint '{endpoint_name}' did not become READY within {timeout}s"
    )


def test_endpoint(
    endpoint_name: str,
    test_image_path: Optional[str] = None,
    test_image_b64: Optional[str] = None,
) -> Dict[str, Any]:
    """Send a smoke-test request to a deployed endpoint."""
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()

    if test_image_path and not test_image_b64:
        with open(test_image_path, "rb") as f:
            test_image_b64 = base64.b64encode(f.read()).decode()

    if not test_image_b64:
        raise ValueError("Provide test_image_path or test_image_b64")

    payload = {"dataframe_records": [{"image": test_image_b64}]}

    response = w.serving_endpoints.query(
        name=endpoint_name,
        dataframe_records=payload["dataframe_records"],
    )

    print(f"Endpoint test response: {response}")
    return {"endpoint_name": endpoint_name, "response": str(response)}
