"""Register a model to Unity Catalog and deploy to Model Serving.

Usage:
    python jobs/deploy.py --config_path configs/detection_yolos_config.yaml --run_id abc123 \
        --model_name catalog.schema.yolos_detection --endpoint_name yolos-detection-endpoint

    python jobs/deploy.py --config_path configs/detection_yolos_config.yaml \
        --model_name catalog.schema.yolos_detection --skip_test

Without --run_id, deploys the model from the last training run, read from the
run manifest in ``output.results_dir``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Support running this file straight from a checkout (a Git folder, a bundle
# deployment, ``python jobs/deploy.py``).  Only the project root goes on the
# path — adding ``src/`` too would make both ``import config`` and
# ``import src.config`` resolve, to two different module objects.
try:
    _this_file = Path(__file__).resolve()
except NameError:  # Databricks spark_python_task exec() context
    _this_file = Path(sys.argv[0]).resolve() if sys.argv else Path(os.getcwd())

_PROJECT_ROOT = _this_file.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(description="Register and deploy a CV model")
    parser.add_argument(
        "--config_path", type=str, default=None,
        help="Path to YAML config file (default: the pipeline config chosen in "
             "jobs/air/pipeline.env, the same one the training stage used)",
    )
    parser.add_argument("--run_id", type=str, default=None,
                        help="MLflow run ID (default: the last training run, from the run manifest)")
    parser.add_argument("--model_uri", type=str, default=None, help="MLflow model URI (preferred over --run_id for artifact resolution)")
    parser.add_argument("--model_name", type=str, default=None, help="Unity Catalog model name (catalog.schema.model)")
    parser.add_argument("--endpoint_name", type=str, default=None, help="Serving endpoint name")
    parser.add_argument("--workload_size", type=str, default=None, help="Endpoint workload size")
    parser.add_argument("--skip_test", action="store_true", help="Skip endpoint smoke test")
    parser.add_argument("--test_image", type=str, default=None, help="Path to test image for validation")
    parser.add_argument(
        "--expected_run_name", type=str, default=None,
        help="Refuse a run manifest unless it was written by the training run of "
             "this name. The bundle passes its own target's training run, so a "
             "results_dir shared between targets cannot deploy the wrong model.",
    )
    args = parser.parse_args()

    from src.config.schema import load_config
    from src.serving.registration import register_model
    from src.serving.deployment import deploy_endpoint, wait_for_ready, test_endpoint

    from src.utils.pipeline_env import pipeline_config_path

    config_path = args.config_path or pipeline_config_path(_PROJECT_ROOT)
    print(f"Pipeline config: {config_path}")
    config = load_config(config_path)
    task_type = config.model.task_type

    if not args.run_id:
        from src.utils.manifest import check_manifest_run, read_run_manifest

        manifest = read_run_manifest(config.output.results_dir)
        check_manifest_run(manifest, args.expected_run_name)
        args.run_id = manifest["run_id"]
        args.model_uri = args.model_uri or manifest.get("model_uri")
        # The manifest records what was actually trained. The config here can
        # differ -- in the bundle the GPU and serverless tasks choose their
        # config in two places -- and the wrapper must match the model.
        trained = manifest.get("task_type")
        if trained and trained != task_type:
            print(
                f"Note: config says task_type={task_type!r} but the training run "
                f"trained {trained!r}; packaging the model as {trained!r}."
            )
            task_type = trained
        print(f"Deploying the model from training run {args.run_id}")

    model_name = args.model_name or config.serving.registered_model_name
    endpoint_name = args.endpoint_name or config.serving.endpoint_name
    workload_size = args.workload_size or config.serving.workload_size

    if not model_name:
        print("ERROR: --model_name is required (or set serving.registered_model_name in config)")
        sys.exit(1)

    # 1. Register model
    print("\n" + "=" * 60)
    print("MODEL REGISTRATION")
    print("=" * 60)
    reg_result = register_model(
        run_id=args.run_id,
        registered_model_name=model_name,
        task_type=task_type,
        model_uri=args.model_uri,
        # "latest" is a reserved alias in Unity Catalog — requesting it makes
        # registration fail *after* the version is created, leaving a version
        # with no alias.  The newest version is addressable without an alias.
        aliases=["champion"],
        tags={"framework": "hf_trainer", "task": task_type},
        validate=True,
        test_image_path=args.test_image,
    )
    print(f"  Model: {reg_result['registered_model_name']}")
    print(f"  Version: {reg_result['model_version']}")
    print(f"  URI: {reg_result['model_uri']}")

    # 2. Deploy endpoint (if endpoint_name provided)
    if endpoint_name:
        print("\n" + "=" * 60)
        print("ENDPOINT DEPLOYMENT")
        print("=" * 60)
        deploy_result = deploy_endpoint(
            endpoint_name=endpoint_name,
            registered_model_name=model_name,
            model_version=str(reg_result["model_version"]),
            workload_size=workload_size,
            scale_to_zero=config.serving.scale_to_zero,
        )
        print(f"  Endpoint: {deploy_result['endpoint_name']}")
        print(f"  Status: {deploy_result['status']}")

        # 3. Wait for ready
        print("\nWaiting for endpoint to become READY...")
        # Pass the version so a redeploy is not reported as done while the
        # endpoint is still serving the previous one.
        wait_for_ready(endpoint_name, expected_version=str(reg_result["model_version"]))

        # 4. Smoke test
        if not args.skip_test:
            if args.test_image:
                print("\nRunning smoke test...")
                test_result = test_endpoint(
                    endpoint_name=endpoint_name,
                    test_image_path=args.test_image,
                )
                print(f"  Test result: {test_result}")
            else:
                print("\nSkipping smoke test (no --test_image provided)")
    else:
        print("\nNo endpoint_name — skipping deployment. Model registered only.")

    print("\nDone.")


if __name__ == "__main__":
    main()
