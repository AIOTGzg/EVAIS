# EVAIS

**Evidence-driven Reasoning Framework for Aerial Visual Instance Search**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CW--AVIS-blue)](https://huggingface.co/datasets/Zoith/CW-AVIS)

EVAIS is the official implementation of the paper *城镇环境下的无人机自主视觉实例搜索：跨天气评测基准集 CW-AVIS 与证据驱动推理框架 EVAIS* (Autonomous Aerial Visual Instance Search in Urban Environments: Cross-Weather Benchmark CW-AVIS and Evidence-driven Reasoning Framework EVAIS).

Given reference images captured at the target site and a text description, EVAIS enables a UAV to search an unknown urban environment, distinguish the specified instance from visually similar objects, and submit its estimated location. The framework combines open-vocabulary detection (Grounding DINO + SAM), asynchronous vision-language reasoning (Qwen3-VL-Plus), a spatial evidence field, and multi-view active verification in the CARLA simulator.

![EVAIS search and verification process](assets/evais_search_process.jpg)

## Highlights

- **Cross-weather benchmark (CW-AVIS):** 6 urban towns, 61 target instances, 2,470 reference images under 21 weather/lighting conditions, 1,093 instance configurations and 3,279 search tasks. The weather/lighting of reference capture and search execution can be configured independently.
- **Asynchronous dual-path perception:** open-vocabulary detection runs continuously while VLM reasoning is executed asynchronously on selected keyframes, so the UAV keeps flying during inference.
- **Evidence-driven navigation:** an Instance Evidence Field (IEF) accumulates instance evidence in 3D, and a Residual Observation Field (ROF) tracks where further observation is needed; both guide waypoint selection.
- **Active verification and rejection memory (AVRM):** the UAV observes a candidate from multiple views to verify its identity, and records rejected candidates to suppress repeated tracking.
- **Reproducible evaluation:** SR, SPL, ST and AUC, together with two-stage weather protocols and deterministic task sampling.

### Results at a glance

Overall results on the CW-AVIS comparison protocol (500 instance configurations × 3 difficulties; see the paper for details):

| Method | SR (%) | SPL (%) | ST (s) | AUC (%) |
|---|---:|---:|---:|---:|
| EVAIS | **59.4** | **48.7** | **43.5** | **52.5** |
| Strongest baseline (PRPSearcher) | 48.8 | 36.9 | 53.0 | 41.9 |

EVAIS improves SR by 21.7% and reduces ST by 17.9% relative to the strongest baseline.

## Method overview

![EVAIS architecture](assets/evais_architecture.jpg)

- **OVDP (Open-Vocabulary Detection Path):** the VLM generates weighted detection phrases from the reference information; Grounding DINO detects candidates and SAM segments their masks, which are back-projected to the world frame.
- **VRGP (Vision-Language Model Reasoning and Grounding Path):** the VLM asynchronously locates plausible instances and landmarks in keyframes; results are written back using the pose and depth captured with the frame.
- **IEF / ROF:** evidence is accumulated in voxels and grouped into candidate clusters; the ROF records residual observation demand and drives exploration when no candidate is worth tracking.
- **AVRM:** a candidate is verified from multiple orbit views; failed candidates are stored in a rejection memory that clears and blocks evidence in the rejection ball.

## Repository structure

| File | Description |
|---|---|
| `run_evais.py` | Batch entry point: task selection, protocol execution, result writing |
| `benchmark.py` | CW-AVIS loading, task planning, evaluation and summary metrics |
| `search_engine.py` | EVAIS decision loop, call/time budgets, asynchronous keyframes, verification |
| `maps.py` | IEF accumulation, ROF updates, candidate clustering, exploration gain, rejection mask |
| `grounded_sam.py` | Grounding DINO detector and shared SAM segmentation wrapper |
| `vlm.py` | Qwen3-VL-Plus client for phrase generation, keyframe grounding and orbit verification |
| `geometry.py` | Pose transforms, depth decoding, back-projection, visibility and orbit viewpoints |
| `simulator.py` | CARLA world, synchronized RGB/depth sensors and UAV motion |
| `config.py`, `params.example.json` | Public protocol constants, private parameters and validation |
| `assets/` | Figures used in this README |

## Installation

### 1. Python environment

Python 3.10 is recommended. Install a PyTorch build matching your CUDA version, then:

```bash
pip install -r requirements.txt
pip install git+https://github.com/IDEA-Research/GroundingDINO.git
pip install git+https://github.com/facebookresearch/segment-anything.git
```

Grounding DINO and Segment Anything should be installed according to their upstream instructions. Grounding DINO additionally requires its own dependencies (for example `supervision`, `transformers` and `timm`) and a BERT text encoder; make sure they are available in the environment.

### 2. CARLA

Install CARLA (0.9.x) from [carla-simulator/carla](https://github.com/carla-simulator/carla) and make the CARLA Python API importable, for example:

```bash
export PYTHONPATH=$CARLA_ROOT/PythonAPI/carla:$PYTHONPATH
```

Start the CARLA server before running EVAIS. The simulator connects to `--host`/`--port`, switches to the task's town when needed, enables synchronous mode, and restores the world settings and weather after each task.

### 3. Model checkpoints and Grounding DINO config

Place the following checkpoints in a weights directory (or set `REF_AVS_WEIGHTS_DIR`):

```text
groundingdino_swint_ogc.pth
sam_vit_h_4b8939.pth
```

Pass the Grounding DINO Swin-T config with `--dino-config`, for example:

```text
GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py
```

### 4. CW-AVIS dataset

Download CW-AVIS from Hugging Face:

https://huggingface.co/datasets/Zoith/CW-AVIS

Extract it to `data/CW-AVIS` or set `REF_AVS_DATASET_DIR`. The expected layout is:

```text
CW-AVIS/
  targets_Town01/
    101_Bus_Stop_in_Front_of_Terrace_Restaurant_by_Bridge/
      target.json
      ref_Clear Noon/
        *.png
      ref_Wet Night/
        *.png
      ...
  targets_Town02/
  ...
  targets_Town10HD/
```

Each `target.json` contains the target id and name, scene description, annotated target position, initial poses for `easy`/`medium`/`hard`, and the number of reference images per weather.

### 5. VLM API

EVAIS uses Qwen3-VL-Plus through the Alibaba Cloud DashScope API. Set:

```bash
export DASHSCOPE_API_KEY=your_key_here
```

Reference images, the target description, selected observations and orbit collages are sent to DashScope during a run. Do not run the code on data that may not be sent to this external service.

### 6. Parameters

Copy `params.example.json` to a private file (for example `params.json`) and fill in every field. `null` in the template means the value must be supplied by the user. Keep the private file out of version control; `params.json` is already ignored by `.gitignore`.

The public protocol constants are fixed in `config.py`: 1280 × 720 images, 300 s time limit, 30 VLM calls and 12 m/s nominal cruise speed. `delta` is used only by the evaluator to decide whether the submitted position is within the allowed horizontal error.

| Parameter | Meaning |
|---|---|
| `rho`, `k` | Evidence accumulation exponent and revisit-suppression exponent (positive) |
| `alpha`, `beta` | Weights of the strongest voxel and mean voxel in candidate utility (non-negative, sum to 1) |
| `tau_E`, `tau_U`, `tau_V`, `tau_f` | Clustering, tracking, verification-trigger and final match thresholds |
| `R_orbit`, `n_orbit`, `n_min`, `r_H` | Orbit radius, number of orbit views, minimum centered views, 3D rejection radius |
| `delta` | Horizontal submission tolerance used by the evaluator (metres) |
| `temperature`, `phrase_tokens`, `locate_tokens`, `verify_tokens` | VLM temperature and output-token limits |
| `box_threshold`, `text_threshold` | Grounding DINO box and text thresholds |
| `keyframe_m`, `keyframe_deg` | Keyframe displacement and orientation-change thresholds |
| `center_fraction` | Central rectangle fraction used to decide whether a candidate is centered in an orbit tile |
| `voxel_m`, `map_half_cells`, `connectivity` | Voxel size, half-size of the horizontal grid and 3D adjacency (6, 18 or 26) |
| `ground_z`, `coverage_samples`, `coverage_drop` | Reference-plane height, coverage subsampling and demand drop for full coverage |
| `near_m`, `far_m`, `fov_deg`, `pitch_deg` | Depth range, camera horizontal FOV and exploration pitch |
| `cruise_z`, `explore_m`, `headings` | Exploration altitude, candidate step distance and number of headings |
| `standoff_m`, `track_height_m`, `orbit_height_m` | Tracking standoff and heights for tracking/orbit views |
| `step_s` | CARLA fixed time step in seconds |

## Usage

### Inspect the dataset

The following command only reads metadata and file names; it does not require CARLA, model weights or an API key:

```bash
python run_evais.py --inspect --dataset data/CW-AVIS
```

### Run a single task

Use a fresh results directory for each run:

```bash
python run_evais.py \
  --dataset data/CW-AVIS \
  --config params.json \
  --weights models/GroundedSAM/weights \
  --dino-config GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
  --host 127.0.0.1 --port 2000 --device cuda:0 \
  --results results/demo \
  --town Town01 --target 101 --difficulty easy \
  --reference-weather "Clear Noon" --search-weather "Wet Night"
```

### Evaluation protocols

Replace the task filters with one of the following protocols:

| Protocol | Description |
|---|---|
| `--protocol comparison --seed 0` | Samples 500 instance configurations without replacement, expands each to three difficulties and searches under `Clear Noon`. `--seed` is required for reproducibility. |
| `--protocol weather` | Uses reference weather in {`Clear Noon`, `Wet Night`, `Hard Rain Sunset`} and searches under all three conditions, forming the 3 × 3 weather combinations. |
| `--protocol search --search-weather "Clear Noon"` | Expands tasks under a specified search weather; combine with `--town`, `--target`, `--reference-weather`, `--difficulty`, `--skip-night` and `--start-index` as needed. |

For `comparison` and `weather`, do not pass `--search-weather`: the execution weather is fixed by the protocol. Use `--inspect` with a protocol to check the number of selected tasks before running.

### Outputs

- `episodes.jsonl`: one JSON record per task, including `SR`, `SPL`, `ST`, `AUC`, `length_m`, `reason`, `calls`, `submitted_xyz`, `final_xyz`, town, target, difficulty and both weather conditions.
- `summary.json`: task count, per-difficulty averages, overall averages, per-weather SR and the cumulative success curve `F`.

Metrics:

- **SR**: fraction of tasks that stop within the budget and submit a position within `delta` of the annotated target.
- **SPL**: success weighted by the ratio of the start-to-target horizontal distance `d0` to the actual flight length `L`; the orbit flight is included in `L`.
- **ST**: mean elapsed search time in seconds over all tasks (including failures).
- **AUC**: mean of `S_i * (1 - T_i / 300)` over all tasks; it rewards both success and early completion.

## Results

![Cumulative success curves](assets/evais_auc_curves.jpg)

*Illustrative cumulative success curves derived from the reported summary metrics; see the paper for the complete tables and analysis.*

## Example cases

![Example search cases](assets/evais_cases.jpg)

*Left: a delivery handover landmark search in which two similar vending machines are distinguished by their surrounding structures. Right: a display-car search where the initial view is occluded by an office building.*

## Implementation notes

- Coordinates follow CARLA's convention: X forward, Y right, Z up. The camera optical center is treated as the UAV position; the horizontal grid is centered at the start pose.
- A mask contributes at most once to each voxel. Evidence writes are checked against the current rejection memory; rejected regions are cleared and blocked for the rest of the task.
- The call budget covers phrase generation, asynchronous keyframe grounding and orbit verification; the last available call is reserved for verification. Time and call limits are enforced per task.
- The search policy only receives the reference information and onboard observations; the annotated target position is used by the evaluator only.

## License and acknowledgements

This project is released under the [MIT License](LICENSE). It builds on and uses the following open-source projects; please follow their licenses:

- [CARLA](https://github.com/carla-simulator/carla)
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- [Segment Anything](https://github.com/facebookresearch/segment-anything)
- [Grounded-Segment-Anything](https://github.com/IDEA-Research/Grounded-Segment-Anything)

Qwen3-VL-Plus is accessed through the Alibaba Cloud DashScope API and is not bundled with this repository. The CW-AVIS dataset is distributed through Hugging Face; see its dataset card for license terms.

This work was supported by the National Natural Science Foundation of China (Grant No. 62372190).

## Citation

If you use EVAIS or CW-AVIS in your research, please cite the paper:

```bibtex
@article{zhao2026evais,
  title  = {城镇环境下的无人机自主视觉实例搜索：跨天气评测基准集 CW-AVIS 与证据驱动推理框架 EVAIS},
  author = {赵胤植 and 吴雨欣 and 黄旭 and 高振国 and 李洋 and 游政贤},
  year   = {2026},
  note   = {Manuscript}
}
```

The BibTeX entry will be updated when the final publication information is available.
