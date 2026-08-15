# ReF-AVS

ReF-AVS is a UAV visual search program. It combines reference-image reasoning,
open-vocabulary perception, spatial mapping, autonomous navigation, and visual
target verification.

## Requirements

- Python 3.10
- A CUDA-capable PyTorch installation
- GroundingDINO and Segment Anything
- A DashScope-compatible VLM API key

```bash
python -m pip install -r requirements.txt
python -m pip install git+https://github.com/IDEA-Research/GroundingDINO.git
python -m pip install git+https://github.com/facebookresearch/segment-anything.git
```

Set the variables shown in `.env.example`, including `DASHSCOPE_API_KEY`.

## External open-source projects

ReF-AVS uses the following open-source projects. Please follow the license
terms of each upstream project when using or redistributing this software.

- [CARLA](https://github.com/carla-simulator/carla): simulator and Python API
- [Grounded-Segment-Anything (Grounded-SAM)](https://github.com/IDEA-Research/Grounded-Segment-Anything): reference integration and model usage
- [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO): open-vocabulary object detection
- [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything): image segmentation
- [PyTorch](https://github.com/pytorch/pytorch): tensor computation and model runtime
- [TorchVision](https://github.com/pytorch/vision): vision utilities and model support
- [OpenCV](https://github.com/opencv/opencv): image processing
- [Pygame](https://github.com/pygame/pygame): runtime visualization
- [NumPy](https://github.com/numpy/numpy): numerical computation
- [Pillow](https://github.com/python-pillow/Pillow): image I/O
- [Requests](https://github.com/psf/requests): HTTP client support

The VLM endpoint used by the example configuration is DashScope (an external
API service, not bundled with this repository).

## Dataset

Download CW-AVIS from:

https://huggingface.co/datasets/Zoith/CW-AVIS

Extract it to `data/CW-AVIS`, or set `REF_AVS_DATASET_DIR` to its location.

## Model checkpoints

Place the following files in `models/GroundedSAM/weights`, or set
`REF_AVS_WEIGHTS_DIR` to another directory:

```text
groundingdino_swint_ogc.pth
sam_vit_h_4b8939.pth
```

## Run

First obtain CARLA from its official repository:

https://github.com/carla-simulator/carla

Place this repository inside the CARLA installation's `PythonAPI` directory:

```text
CARLA/
  PythonAPI/
    ReF-AVS/
```

Then run:

```bash
python launch_simulator.py --no-launch -m Town01
python main/run_ref_avs.py --dataset data/CW-AVIS --results results
```

Optional filters:

```bash
python main/run_ref_avs.py --dataset data/CW-AVIS --town Town01
python main/run_ref_avs.py --dataset data/CW-AVIS --start-index 10
python main/run_ref_avs.py --dataset data/CW-AVIS --skip-night
```

## License

Released under the [MIT License](LICENSE).
