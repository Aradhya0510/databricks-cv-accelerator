# CV Accelerator App

A Streamlit app, deployed as a [Databricks App](https://docs.databricks.com/en/dev-tools/databricks-apps/index.html), for the CV accelerator's whole lifecycle in a browser: build a config, explore the data, launch training on AI Runtime, compare runs, register to Unity Catalog, deploy to Model Serving, test the endpoint and monitor it.

The app itself runs on CPU and computes nothing heavy. Training runs as an AI Runtime job, built from the same code and configs as the [main framework](../README.md). Everything else is API calls, which the app makes as its own service principal rather than as the signed-in user.

- [How it fits together](#how-it-fits-together)
- [Pages](#pages)
- [Deploying the app](#deploying-the-app)
- [Limitations](#limitations)
- [Further reading](#further-reading)

## How it fits together

```mermaid
flowchart LR
    U["You, in a browser"] --> APP

    subgraph APP["Databricks App · CPU"]
        direction TB
        PAGES["9 Streamlit pages"]
        CLIENT["utils/databricks_client.py<br/>Databricks SDK + MLflow"]
        PAGES --> CLIENT
    end

    subgraph WS["Your workspace"]
        direction TB
        VOL[("UC Volume<br/>configs · data · results")]
        JOBS["Jobs API<br/>ai_runtime_task"]
        AIR["AI Runtime GPU<br/>jobs/train.py"]
        ML[("MLflow<br/>runs · metrics")]
        REG["UC model registry"]
        EP["Model Serving"]
        SYS[("System tables")]
    end

    CLIENT -- "save config" --> VOL
    CLIENT -- "launch training" --> JOBS --> AIR
    AIR --> ML
    AIR --> VOL
    CLIENT -- "dashboards, comparison" --> ML
    CLIENT -- register --> REG
    CLIENT -- "deploy, query" --> EP
    CLIENT -- monitor --> SYS
```

**Launching training.** An `ai_runtime_task` can't be given arguments. To launch a run, the app therefore:

1. saves the config to a Volume path;
2. packages the project folder as a tarball (`code_source_path` must be a tarball);
3. writes a small per-job script that runs `jobs/train.py` with that config;
4. creates a job with one `ai_runtime_task` on the accelerator you chose, placed in the config's MLflow experiment.

The run then behaves exactly like `databricks air run -f air/train.yaml`: one DDP process per GPU, a Volume-backed resume, and the run manifest in `output.results_dir`.

## Pages

| Page | What it does |
|---|---|
| ⚙️ **Config Setup** | Build a config from forms (task, model, data paths, training and serving settings), preview the YAML, save it to a Volume and set it as active. Existing YAML files can also be loaded, including ones that use `data.hub_dataset`. |
| 📊 **Data EDA** | Scan a Volume dataset: image counts and sizes, class distribution, annotated samples (COCO boxes and masks), and validation of annotations against images. |
| 🚀 **Training** | Pick an accelerator (A10, H100, 8×H100, 8×B300) and launch the job described above. Follow its state and live MLflow metrics, cancel it, and keep a history of launched runs. |
| 📈 **Evaluation** | Load runs from the experiment, view their metrics and evaluation outputs, compare runs side by side, and download a JSON or Markdown report. |
| 📦 **Model Registration** | Register a run's model to Unity Catalog with a description and tags, and browse registered models and versions. |
| 🌐 **Deployment** | Create or update a Model Serving endpoint (workload size, scale-to-zero), list active endpoints, smoke-test or delete them. |
| 🎮 **Inference** | Send an uploaded image, a batch of images or an image URL to an endpoint, and view the boxes, labels or masks it returns. |
| 📜 **History** | An activity log of this app session, simple analytics, preferences, and export/import of the app's local state. |
| 📡 **Monitoring** | Endpoint health, request volume, latency and errors, and the predicted class distribution, read from system tables. |

## Deploying the app

**You need:** a workspace with Databricks Apps, AI Runtime and Unity Catalog, plus a Volume for configs and data. The repository must be in the workspace as a Git folder, because training jobs are built from it.

```bash
# From the repository root
databricks sync ./lakehouse_app /Workspace/Users/<you>/cv-accelerator-app
databricks apps create cv-accelerator
databricks apps deploy cv-accelerator \
    --source-code-path /Workspace/Users/<you>/cv-accelerator-app
```

`app.yaml` starts Streamlit headless and keeps XSRF protection on, because the app launches jobs, registers models and creates endpoints. It does all of that as its service principal, so grant the principal (find it with `databricks apps get cv-accelerator -o json | jq -r .service_principal_client_id`):

| Resource | Permission |
|---|---|
| Volume holding configs, data and results | `READ VOLUME`, `WRITE VOLUME` |
| Workspace folder holding the repository | `CAN READ` (to package it for jobs) |
| Jobs | permission to create and run jobs; AI Runtime enabled |
| MLflow experiment | `CAN EDIT` |
| Catalog / schema for models | `USE CATALOG`, `USE SCHEMA`, `CREATE MODEL` |
| Serving endpoints | `CAN MANAGE` to create them, `CAN QUERY` to test them |
| `system.serving` tables | `SELECT`, for the Monitoring page |

To run it locally against a workspace, configure the Databricks CLI and run `pip install -r requirements.txt && streamlit run app.py`.

## Limitations

- **Batch inference** on the Deployment page is a placeholder: it collects the inputs but does not submit a job yet. Use the endpoint, or `notebooks/03_model_evaluation.py`, for bulk predictions.
- **Hub datasets** can be trained from a loaded YAML config, but the forms and the Data EDA page work with Volume paths only.
- The app launches **training** only. Evaluation and deployment pages work on runs and models that already exist. For the full train → evaluate → deploy pipeline with its environment isolation, use the bundle (`databricks bundle run cv_training_pipeline`).
- History, preferences and the run list live in the app session's local state, not in a shared store.

## Further reading

- [QUICK_START.md](QUICK_START.md): a guided first run through the pages.
- [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md): deployment, permissions and operations in more detail.
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md): common errors.
- The framework itself: [README](../README.md) and [GETTING_STARTED](../GETTING_STARTED.md).
