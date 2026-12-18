# Databricks CV Accelerator

Fine-tune **Hugging Face vision models** for detection, classification and segmentation on **Databricks AI Runtime** (serverless GPUs) and come out with a governed Unity Catalog model behind a Model Serving endpoint. One YAML config drives the whole pipeline: train, evaluate, register, deploy and monitor. There are no clusters to manage.

Start from any `AutoModelFor{ObjectDetection, ImageClassification, SemanticSegmentation, UniversalSegmentation}` checkpoint on the Hub. Training data can be COCO annotations, an ImageFolder or mask PNGs in a Volume, or a Hugging Face Hub dataset. Gated or private repos use a token kept in a Databricks secret, and the trained model can optionally be pushed back to the Hub.

```yaml
# configs/classification_vit_hub_beans_config.yaml, abridged: nothing to upload first
model:
  model_name: google/vit-base-patch16-224-in21k   # any Hub checkpoint, or a /Volumes snapshot
  task_type: classification
  num_classes: 3
data:
  hub_dataset: AI-Lab-Makerere/beans              # or train_data_path + val_data_path
  label_column: labels                            # its ClassLabel names become the served labels
```

## Contents

- [What it covers](#what-it-covers)
- [Quick start](#quick-start)
- [Architecture](#architecture)
- [Working with the Hugging Face Hub](#working-with-the-hugging-face-hub)
- [Data formats](#data-formats)
- [Models](#models)
- [Extending](#extending)
- [Running on AI Runtime](#running-on-ai-runtime)
- [Project structure](#project-structure)
- [Testing](#testing)

## What it covers

| Task | Models | Data | Eval metric |
|---|---|---|---|
| Object detection | DETR, Conditional DETR, Deformable DETR, RT-DETR, YOLOS, any `AutoModelForObjectDetection` | COCO instances JSON, or a Hub dataset with `objects` | COCO-style mAP (torchmetrics) |
| Image classification | ViT, ConvNeXt, Swin, ResNet, any `AutoModelForImageClassification` | ImageFolder (`class/image.jpg`), or a Hub dataset | Accuracy, macro P/R/F1 |
| Segmentation | SegFormer, Mask2Former, MaskFormer, OneFormer, UperNet, BEiT, DPT | COCO instances, COCO panoptic, ADE20K-style masks, or a Hub dataset | mIoU |

| You bring (Hugging Face) | It runs on (Databricks) | You get |
|---|---|---|
| A Hub checkpoint, or a snapshot of one in a UC Volume | AI Runtime GPUs (A10 → 8×B300), one DDP process per GPU | An MLflow run with metrics, checkpoints, the model and its image processor |
| A Hub dataset, or images and annotations in a Volume | Volume inputs staged to local disk once per node | A UC model version with alias `champion` |
| A Hub token, for gated or private repos | A Databricks secret, read once per node | A Model Serving endpoint that returns class names, plus a monitoring job |

Switching models usually means changing one line:

```yaml
model:
  model_name: nvidia/segformer-b3-finetuned-ade-512-512   # any HF checkpoint
  task_type: segmentation                                  # detection | classification | segmentation
```

## Quick start

**Prerequisites:** a workspace with [AI Runtime](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/) and serverless compute, Unity Catalog (a Volume, plus a catalog and schema you can register models in), Model Serving, and Databricks CLI 1.6.0 or newer (for `ai_runtime_task` in bundles). **[GETTING_STARTED.md](GETTING_STARTED.md)** walks through it step by step.

```bash
# 1. Pick a config and fill in its <catalog>/<schema>/<volume> placeholders.
#    output.results_dir must be a Volume path: every stage reads the run manifest there.
cp configs/classification_vit_hub_beans_config.yaml configs/my_config.yaml

# 2. Train on AI Runtime from your laptop ...
databricks air run -f air/train.yaml --watch \
    --override env_variables.CV_CONFIG_PATH=configs/my_config.yaml

# ... evaluate the model that run produced ...
databricks air run -f air/evaluate.yaml --watch \
    --override env_variables.CV_CONFIG_PATH=configs/my_config.yaml

# ... and register and deploy it.
python jobs/deploy.py --config_path configs/my_config.yaml \
    --model_name main.cv.beans_vit --endpoint_name beans-vit
```

Or run the whole pipeline as a job. Choose the config in `jobs/air/pipeline.env`, then:

```bash
databricks bundle deploy --target dev \
    --var catalog=my_catalog --var schema=my_schema \
    --var model_name=beans_vit --var endpoint_name=beans-vit-dev
databricks bundle run cv_training_pipeline --target dev \
    --var catalog=my_catalog --var schema=my_schema \
    --var model_name=beans_vit --var endpoint_name=beans-vit-dev
```

The bundle registers and deploys under these variables, not the config's `serving` section. Without them it uses its defaults, `main.cv_dev.detr_detection` and `detr-detection-endpoint-dev`, whichever config you run. If a GPU stage fails, the Jobs UI shows only "An error occurred during execution of task AI Runtime Task"; the real error is in `databricks air logs <run-id>` (find the run with `databricks air list --all-status`).

To work interactively, open `notebooks/01`–`05` on AI Runtime with the **AI v6** environment. Or use the Streamlit app in [`lakehouse_app/`](lakehouse_app/README.md), which covers the same lifecycle from a browser.

## Architecture

### System overview

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        direction TB
        HFM["Hugging Face checkpoint<br/>or its Volume snapshot"]
        HFD["Hub dataset, or images +<br/>annotations in a Volume"]
        SEC["Databricks secret<br/>(Hub token)"]
    end

    subgraph AIR["AI Runtime · serverless GPU"]
        direction LR
        TR["train"] --> EV["evaluate"]
    end

    subgraph STATE["Shared state"]
        direction TB
        ML[("MLflow run<br/>metrics · model · processor")]
        VOL[("UC Volume<br/>checkpoints · run manifest")]
    end

    subgraph CPU["Serverless CPU"]
        direction TB
        RD["register_and_deploy"]
        MON["monitor<br/>(scheduled)"]
    end

    REG["Unity Catalog<br/>model version · champion"]
    EP["Model Serving<br/>endpoint"]
    OUT["Hugging Face repo<br/>(optional push)"]

    IN --> TR
    AIR <-.-> STATE
    EV --> RD --> REG --> EP
    EP -. system tables .-> MON
    TR -. push_to_hub .-> OUT
```

Training and evaluation run as `ai_runtime_task`s on GPUs. Registration, deployment and monitoring run on serverless CPU, so waiting for an endpoint never holds a GPU. Training logs to an MLflow run. Evaluation loads the model from that run and writes its metrics, error analysis and benchmark as JSON files in `output.results_dir`; it does not log to MLflow.

### The pipeline and its hand-off

An `ai_runtime_task` takes no arguments and cannot pass task values. Two small files therefore connect the stages. `jobs/air/pipeline.env` chooses the config. A **run manifest** in `output.results_dir` carries the trained model to the later stages.

```mermaid
sequenceDiagram
    autonumber
    participant ENV as pipeline.env
    participant T as train (GPU)
    participant E as evaluate (GPU)
    participant D as register_and_deploy (CPU)
    participant M as run_manifest.json
    participant F as MLflow · UC · Serving

    ENV->>T: CV_CONFIG_PATH
    T->>F: metrics, model + image processor, in the AI Runtime run
    T->>M: run_id, run_name, experiment_id, model_uri, task_type
    M->>E: which model to evaluate
    E->>E: mAP / accuracy / mIoU, error analysis, latency,<br/>as JSON in results_dir
    M->>D: model_uri, task_type, run_name
    D->>D: refuse a manifest from another target's run
    D->>F: wrap as task PyFunc, validate, register (alias champion)
    D->>F: deploy, wait until the new version is READY
```

The `dev`, `staging` and `prod` targets each have their own experiment, UC model and endpoint, so a dev run cannot move prod's `champion` alias. Deploy refuses a manifest unless the training run that wrote it is `<target>-train`. It also waits for the endpoint to report the new version as ready: a failed or cancelled config update fails the job instead of passing on the old version. Run `jobs/deploy.py` by hand with `--test_image` to also send the endpoint a smoke-test request; the bundle does not pass one.

**Request parameters.** The served model accepts optional `params`:

| Task | Param | Default | Effect |
|---|---|---|---|
| Detection | `confidence_threshold` | `0.5` | Drop boxes scoring below it. Lower it when a model's scores sit below the default and the endpoint returns no boxes. |
| Detection | `max_detections` | `100` | Keep at most this many boxes per image. |
| Classification | `top_k` | `5` | Number of ranked classes returned in `top_k`. |
| Segmentation | `max_size` | `0` | Cap on the returned map's longest side; a larger map is scaled down to it. `0` returns the map at the image's size. |
| Segmentation | `output_format` | `"list"` | `"png_base64"` returns the map as a base64 PNG of class ids, far smaller than nested lists. |
| Segmentation | `confidence_threshold` | `0.0` (off) | Pixels whose top score is below it get `uncertain_label` instead of a guess, and the response adds `uncertain_fraction`. |
| Segmentation | `uncertain_label` | `255` | The class id given to those pixels. |

The CLI's `databricks serving-endpoints query` drops `params`, so send them through the REST API, the SDK, or `databricks api post`:

```bash
databricks api post /serving-endpoints/<endpoint>/invocations \
    --json '{"dataframe_records": [{"image": "<base64 image>"}], "params": {"confidence_threshold": 0.1}}'
```

### Inside the training stage

```mermaid
flowchart TB
    CFG["YAML config"] --> PC["PipelineConfig<br/>(Pydantic v2, validated)"] --> ENG["TrainingEngine"]
    ENG --> STG["once per node: Hub token from secret,<br/>stage /Volumes to local disk or prefetch Hub dataset"]
    STG --> TASKS

    subgraph TASKS["TaskRegistry picks one task"]
        direction LR
        DET["detection"] ~~~ CLS["classification"] ~~~ SEG["segmentation"]
    end

    subgraph DATA["Datasets"]
        direction LR
        COCO["COCO instances / panoptic"] ~~~ IMF["ImageFolder · mask PNGs"] ~~~ HUBDS["Hugging Face Hub"]
    end

    subgraph ADAPT["Model family (from config.json model_type)"]
        direction LR
        PROC["image processor<br/>sized as it expects"] ~~~ IA["input adapter<br/>targets in the family's format"] ~~~ OA["output adapter<br/>post-processing for metrics + serving"]
    end

    TASKS --> DATA --> NAMES["class names from the data<br/>written into id2label"]
    NAMES --> ADAPT --> TRN["CVTrainer (HF Trainer)<br/>DDP · resume from Volume checkpoint"]
    TRN --> ART["model + processor artifacts"]
    ART --> MLF[("MLflow run")]
    ART --> MAN["run manifest"]
    ART -. optional .-> PUSH["push to the Hub"]
```

The engine and trainer know nothing task-specific. Each task supplies its model, datasets, collate function, optimizer, loss and evaluation. The model-family adapters capture what differs between architectures.

### How a model family is chosen

```mermaid
flowchart LR
    CK["model.model_name<br/>Hub id or /Volumes path"] --> CJ{"config.json<br/>readable?"}
    CJ -- yes --> MT{"model_type has<br/>a family entry?"}
    CJ -- no --> NM{"name contains<br/>a family key?"}
    MT -- yes --> FAM["that family"]
    MT -- no --> NM
    NM -- yes --> FAM
    NM -- no --> DEF["default<br/>DETR-style targets (detection)<br/>semantic (segmentation)"]
```

The checkpoint's own `model_type` decides, so a snapshot at `/Volumes/.../base_model` or a fine-tune called `acme/ppe-detector` gets the right adapter. Detectors without an entry (Deformable DETR, DAB-DETR, D-FINE, ...) train through the default, because every transformers detector takes normalised `cx, cy, w, h` boxes with `class_labels`.

### Multi-GPU

```mermaid
flowchart LR
    A["AI Runtime starts<br/>jobs/train.py on each node"] --> B{"LOCAL_RANK set?"}
    B -- "yes: already a worker" --> W["train on this GPU"]
    B -- no --> C["read Hub token · stage data<br/>(once per node)"]
    C --> D{"GPUs × nodes > 1?"}
    D -- no --> S["train in this process"]
    D -- yes --> T["relaunch under torchrun<br/>with the staged config"]
    T --> W
    W --> R0["rank 0 logs into the run<br/>AI Runtime created"]
```

Real DDP needs one process per GPU. A single process that sees several GPUs gets `nn.DataParallel`, which is slower and treats `batch_size` as the total batch. Validation metrics are gathered from every rank before they are reported. In a notebook, `TrainingEngine.train()` fans out with `serverless_gpu`'s `@distributed`. `--num_gpus 1` forces a single process.

## Working with the Hugging Face Hub

### Gated and private repos

Store a read token as a Databricks secret and give the job's identity read access to it:

```bash
databricks secrets create-scope hf
databricks secrets put-secret hf token              # paste the token
databricks secrets put-acl hf <job-principal> READ  # if the job runs as someone else
```

```yaml
hub:
  token_secret: hf/token
```

The secret is read once per node through the Databricks SDK and exported as `HF_TOKEN` for `transformers`, `datasets` and `huggingface_hub`, and torchrun workers inherit it. A token already in the environment wins. A gated or missing repo fails with a message naming the fix, not an `OSError` from inside `from_pretrained`.

### Hub datasets

Set `data.hub_dataset` instead of `train_data_path`/`val_data_path`. Both splits are downloaded once per node before training starts, and every GPU worker reads them from the cache.

```yaml
data:
  hub_dataset: rishitdagli/cppe-5     # any Hub dataset id
  hub_dataset_config: null            # the dataset's config name, if it has several
  hub_revision: null                  # pin a commit or tag
  hub_train_split: train              # any split expression, e.g. train[:90%]
  hub_val_split: test                 # default: validation
  image_column: image
  # classification
  label_column: label                 # integer ids; a ClassLabel brings its names
  # detection
  objects_column: objects             # {bbox: [[...], ...], category: [...]}
  bbox_key: bbox
  category_key: category
  bbox_format: coco                   # coco = [x, y, w, h]; pascal_voc = [x1, y1, x2, y2]
  # segmentation (semantic)
  mask_column: annotation             # single-channel, pixel value = class id
```

Hub samples go through the same augmentation and model-family adapters as files do. Detection boxes are converted to the absolute `[x1, y1, x2, y2]` that the COCO path produces, so nothing downstream can tell the two sources apart.

**Class names.** When the config does not set `model.class_names`, the names that come with the data are written into the model config (`id2label`), so the endpoint returns `"bean_rust"` rather than `LABEL_1`. Those names are a Hub `ClassLabel`'s or an ImageFolder's directory names. A dataset with more classes than `model.num_classes` fails before training, rather than producing out-of-range labels.

### Snapshot a model into a Volume

```bash
python jobs/download_model.py \
    --repo_id facebook/detr-resnet-50 \
    --target_dir /Volumes/main/cv/models/detr-resnet-50 \
    --revision <commit>
```

Point `model.model_name` at the target directory. Training then makes no download per run or per node and needs no token, and an upstream push cannot change the weights. Re-running is a no-op, and an interrupted download is redone.

### Publish the result

```yaml
hub:
  token_secret: hf/token             # a token with write access
  push_to_hub: my-org/ppe-detector
  push_private: true                 # the default
```

The logged model and its image processor are uploaded after training, and the MLflow run is tagged `hub_repo`. Unity Catalog remains the system of record.

## Data formats

MS COCO (`pycocotools`) is the shared annotation layer. A `COCODataSource` wraps `pycocotools.COCO`, so one `instances_*.json` can drive both detection (boxes) and segmentation (per-instance masks via `annToMask()`).

| Task | Format | Config |
|---|---|---|
| Detection | COCO instances | `train_data_path` (images) + `train_annotation_file` (`instances_*.json`), same for `val_` |
| Classification | ImageFolder | `train_data_path/<class_name>/<image>`, same for `val_data_path` |
| Segmentation | COCO instances *(preferred)* | as detection. Instance masks are kept for universal models (Mask2Former) and flattened to class maps for semantic models (SegFormer). |
| Segmentation | COCO panoptic | `train_annotation_file: panoptic_*.json`, with the RGB panoptic PNGs beside it |
| Segmentation | ADE20K-style masks | no annotation file: `images/0001.jpg` + `masks/0001.png` (pixel value = class id) |
| Any | Hugging Face Hub | `data.hub_dataset`, as [above](#hub-datasets) |

The segmentation format is detected from the annotation file (`"bbox"` means instances, `"segments_info"` means panoptic). Every format works with every segmentation model.

`/Volumes` inputs are copied to local disk once per node before training (`data.stage_to_local`, on by default). Image datasets are many small files re-read every epoch, which is the access pattern UC Volumes serve worst.

## Models

Any checkpoint that loads with the task's `AutoModel` class should work:

| Task | AutoModel class |
|---|---|
| Detection | `AutoModelForObjectDetection` |
| Classification | `AutoModelForImageClassification` |
| Segmentation (semantic) | `AutoModelForSemanticSegmentation` |
| Segmentation (universal) | `AutoModelForUniversalSegmentation` |

Image processors are sized in the form each one expects. ViT and SegFormer take `height`/`width`. ConvNeXt and CLIP take `shortest_edge` plus a crop. The DETR family takes a shortest/longest edge, which is replaced with a fixed size so batches stay uniform. `model.image_size` sets the size.

### Example configs and families

| Model | Hugging Face ID | Family | Config |
|---|---|---|---|
| DETR | `facebook/detr-resnet-50` | `detr` (pixel mask) | `detection_detr_config.yaml` |
| Conditional DETR | `microsoft/conditional-detr-resnet-50` | `conditional-detr` (pixel mask) | `detection_conditional_detr_config.yaml` |
| RT-DETR | `PekingU/rtdetr_r50vd` | `rt-detr` | `detection_rtdetr_config.yaml` |
| YOLOS | `hustvl/yolos-base` | `yolos` | `detection_yolos_config.yaml` |
| Deformable DETR, DAB-DETR, ... | — | default (DETR-style) | — |
| ViT | `google/vit-base-patch16-224` | — | `classification_vit_config.yaml` |
| ViT on a Hub dataset | `google/vit-base-patch16-224-in21k` + `AI-Lab-Makerere/beans` | — | `classification_vit_hub_beans_config.yaml` |
| SegFormer | `nvidia/segformer-b3-finetuned-ade-512-512` | `segformer` (semantic) | `segmentation_segformer_config.yaml` |
| Mask2Former | `facebook/mask2former-swin-base-ade-semantic` | `mask2former` (universal) | `segmentation_mask2former*_config.yaml` |
| MaskFormer, OneFormer | — | universal | — |
| UperNet, BEiT, DPT | — | semantic | — |

The offline test suite exercises, among others, processors for ViT, ConvNeXt, CLIP and DETR, a Deformable DETR training step through the default family, and family detection from snapshot paths. DETA is not supported: transformers v5 removed it.

## Extending

### A new architecture

For most models, change `model_name` and nothing else. Add a family entry only when an architecture differs from its task's default, in `src/tasks/detection/adapters.py` or `src/tasks/segmentation/adapters.py`. Name the key after the architecture's `model_type`:

```python
_FAMILY_CONFIGS["my-arch"] = DetectionFamilyConfig(
    requires_pixel_mask=True,
    output_logits_attr="logits",
    output_boxes_attr="pred_boxes",
)

_FAMILY_CONFIGS["my-seg-model"] = SegmentationFamilyConfig(
    model_type="universal",            # or "semantic"
    requires_pixel_mask=True,
    reduce_labels=False,
    output_logits_attr="class_queries_logits",
)
```

The key is matched against `config.json`'s `model_type` first (ignoring `-` and `_`) and against the model name second.

### A new task

```python
from src.registry import TaskRegistry

@TaskRegistry.register("depth_estimation")
class DepthEstimationTask:
    def get_model(self, model_cfg): ...
    def get_processor(self, model_cfg): ...
    def get_train_dataset(self, config): ...
    def get_val_dataset(self, config): ...
    def get_collate_fn(self): ...
    def create_optimizer_and_scheduler(self, model, config, num_training_steps): ...
    def compute_loss(model, inputs, return_outputs=False): ...
    def get_eval_fn(self, model_cfg): ...
```

Import the module in `src/engine/engine.py` and `src/evaluation/engine.py`. For serving, add a PyFunc wrapper in `src/serving/pyfunc.py` and a branch for the task in `src/serving/registration.py`, which picks the wrapper and the input example used to validate it. The engine, evaluation and job scripts need no other change. Use `src.utils.hub_datasets.load_hub_split` to give the task Hub datasets.

## Running on AI Runtime

Jobs start from the **Databricks AI environment v6** (`databricks_ai_v6`: Python 3.12, torch, transformers 5, MLflow 3). `requirements_runtime.txt` adds pycocotools, timm and albumentations, and a test keeps that list identical in the bundle and in `air/`. Hugging Face libraries (`transformers`, `datasets`, `huggingface_hub`) come from the environment and are deliberately not listed.

| Where | How | Multi-GPU |
|---|---|---|
| Laptop → GPU | `databricks air run -f air/train.yaml` | `jobs/train.py` relaunches under `torchrun` |
| Scheduled job | `databricks.yml` (`ai_runtime_task`) | same |
| Notebook | attach to AI Runtime, `TrainingEngine(config).train()` | `serverless_gpu` `@distributed` |

| `accelerator_type` | GPUs |
|---|---|
| `GPU_1xA10` (default) | 1 × A10, 24 GB |
| `GPU_1xH100` | 1 × H100, 80 GB |
| `GPU_8xH100` | 8 × H100, one DDP process per GPU |
| `GPU_8xB300` | 8 × B300, one DDP process per GPU (Public Preview) |

**Scaling up.** Request more GPUs when you launch; the training config doesn't change. The count is the total across nodes, so asking for more than one node's GPUs runs multi-node, with one process per GPU:

```bash
# databricks air run: 2 nodes × 1 A10
databricks air run -f air/train.yaml \
    --override compute.accelerator_type=GPU_1xA10 --override compute.num_accelerators=2

# Bundle
databricks bundle deploy --target dev --var accelerator_type=GPU_1xA10 --var accelerator_count=2
```

Add `--dry-run` to check that the accelerator type supports multi-node in your workspace. `batch_size` is per GPU, so the global batch grows with the GPU count; adjust `learning_rate` or `batch_size` to keep results comparable. Across A10 nodes the gain depends on the model; heavier steps scale better. `databricks air logs <run-id> --node N` shows one node's logs.

**MLflow.** AI Runtime creates the run for CLI, bundle and `@distributed` runs and hands it over as `MLFLOW_RUN_ID`. Training logs into that run, so its experiment (`experiment_name` in `air/*.yaml`, `experiment` in the bundle) is where results land.

**Long runs and retries.** Set `training.volume_checkpoint_dir` and `training.resume_from_checkpoint: latest`. Checkpoints are copied atomically into the Volume, and a retried task resumes from the newest complete one. Set `training.checkpoint_every_n_steps` to save every N steps instead of every epoch (evaluation follows the same schedule). A multi-node run can't replace a failed node, so a lost node fails the task; the bundle's train task and `air/train.yaml` retry it, and the retry resumes from the Volume. Each attempt logs to its own MLflow run, so a retried job leaves a FAILED run in the experiment next to the one that finished.

## Project structure

```
src/
├── config/schema.py              # Pydantic v2 config (model, data, hub, training, mlflow, serving, ...)
├── registry.py                   # TaskRegistry
├── engine/                       # TrainingEngine, torchrun relaunch, CVTrainer, Volume checkpoints
├── tasks/
│   ├── detection/                # Task, COCO + Hub datasets, family adapters
│   ├── classification/           # Task, ImageFolder + Hub datasets
│   └── segmentation/             # Task, COCO / panoptic / mask / Hub datasets, family adapters
├── evaluation/engine.py          # Metrics, error analysis, latency benchmarks
├── serving/                      # Artifacts, PyFunc wrappers, UC registration, deployment
├── monitoring/                   # Endpoint health from system tables
└── utils/
    ├── hub.py                    # Hub token from a secret, error hints, snapshot, push
    ├── hub_datasets.py           # Hub image datasets
    ├── hf.py                     # transformers v5 pins, processor sizing, family matching
    ├── coco.py                   # COCODataSource, shared by detection and segmentation
    ├── labels.py                 # Class names into id2label
    ├── environment.py            # Process topology, /Volumes → local staging
    ├── manifest.py               # Run manifest: training → evaluate / deploy
    └── pipeline_env.py           # Reads jobs/air/pipeline.env

jobs/                             # train, evaluate, deploy, monitor, download_model
└── air/                          # AI Runtime command scripts + pipeline.env
air/                              # `databricks air run` workloads
configs/                          # Example configs
notebooks/                        # 01 data exploration → 05 monitoring
lakehouse_app/                    # Streamlit app (Databricks App)
databricks.yml                    # Bundle: pipeline + monitoring jobs, dev/staging/prod
```

## Testing

```bash
pip install -e ".[dev]"
HF_HUB_OFFLINE=1 pytest
```

The suite is offline and CPU-only by design. Models and processors are built from configs in code, Hub datasets are built in memory, and the Databricks SDK and Hub clients are stubbed. It covers end-to-end training → evaluation → registration → serving against a local MLflow store, the manifest and deploy guards, the bundle definition, the Hub integration and the architecture coverage described above.

## License

Apache License 2.0. See [LICENSE](LICENSE).
