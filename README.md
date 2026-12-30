# SM Rice Detection – YOLOv7-tiny

Object detection on rice sample images with a YOLOv7-tiny model trained on 6 classes:
`OT`, `MFM`, `IFM`, `AO`, `OFG`, `OFM` (class ids 0–5, in that order).

[![Download model](https://img.shields.io/badge/Download-trained%20model%20(12%20MB)-2ea44f)](https://github.com/Gauravpandey0025/smrice-yolov7-tiny/raw/main/weights/smrice_yolov7_tiny_best.pt)
[![mAP@.5](https://img.shields.io/badge/mAP%40.5-0.987-blue)](#results)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-lightgrey)](LICENSE.md)

![Example detections on a rice sample](results/sample_detection.jpg)

**Contents:** [Model](#model) · [Results](#results) · [Setup](#setup) · [Detect](#detect) · [Dataset](#dataset) · [Evaluate](#evaluate) · [Train](#train) · [Repository layout](#repository-layout) · [License](#credits-and-license)

## Model

| | |
|---|---|
| **Download** | [smrice_yolov7_tiny_best.pt](https://github.com/Gauravpandey0025/smrice-yolov7-tiny/raw/main/weights/smrice_yolov7_tiny_best.pt) (12 MB) |
| **Architecture** | YOLOv7-tiny, 6.0 M parameters |
| **Input size** | 640 × 640 |
| **Classes** | `0` OT, `1` MFM, `2` IFM, `3` AO, `4` OFG, `5` OFM |
| **SHA-256** | `48bc369e22d984aa68c27f967a6fb2d6fbc4cd9198cd4cb2b2ea260ce6568641` |

The model is also included when you clone this repository, at `weights/smrice_yolov7_tiny_best.pt`.

## Results

Final model (`weights/smrice_yolov7_tiny_best.pt`) on the validation set: 377 images, 3,974 objects, 640 px.

| Class | Labels | Precision | Recall | mAP@.5 | mAP@.5:.95 |
|---|---:|---:|---:|---:|---:|
| **all** | 3974 | 0.973 | 0.971 | 0.987 | 0.816 |
| OT  | 714 | 0.989 | 0.989 | 0.995 | 0.920 |
| MFM | 744 | 0.984 | 0.977 | 0.994 | 0.858 |
| IFM | 723 | 0.946 | 0.978 | 0.994 | 0.823 |
| AO  | 351 | 0.958 | 0.906 | 0.948 | 0.534 |
| OFG | 733 | 0.990 | 0.996 | 0.997 | 0.882 |
| OFM | 709 | 0.973 | 0.980 | 0.995 | 0.883 |

The confusion matrix and precision/recall curves are in [results/validation](results/validation).

<details>
<summary>Training curves</summary>

![Training results](results/training/results.png)

</details>

## Setup

Developed with Python 3.9 and PyTorch 2.6 (CUDA 12.4).

```bash
git clone https://github.com/Gauravpandey0025/smrice-yolov7-tiny.git
cd smrice-yolov7-tiny
python3.9 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Detect

```bash
python detect.py --weights weights/smrice_yolov7_tiny_best.pt --source samples/images \
    --img-size 640 --conf-thres 0.25 --no-trace
```

This runs on the 2 example images in `samples/images`. To test your own, change `--source` to an image or folder; use images
similar to the examples (rice spread on a blue background), since the model was trained on that setup.

Annotated images are saved to `runs/detect/exp`. Add `--device cpu` to run without a GPU.

## Dataset

| Split | Images |
|---|---:|
| train | 3,287 |
| val | 377 |
| test | 1 |

The images (about 7 GB) are too large for git. Copy them into `dataset/train/images`,
`dataset/val/images` and `dataset/test/images`. Each image must have the same file name as its label file.

## Evaluate

Requires the validation images.

```bash
python test.py --weights weights/smrice_yolov7_tiny_best.pt --data data/smrice.yaml \
    --img-size 640 --batch-size 32 --task val --no-trace
```

For a per-image comparison of predictions and labels:

```bash
python detect.py --weights weights/smrice_yolov7_tiny_best.pt --source dataset/val/images \
    --save-txt --save-conf --no-trace --name val
python compare_val.py dataset/val/labels runs/detect/val/labels dataset/val/images runs/compare_val
```

## Train

Download the pretrained [yolov7-tiny.pt](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt)
into `weights/`, then:

```bash
python train.py --weights weights/yolov7-tiny.pt --cfg cfg/training/yolov7-tiny-smrice.yaml \
    --data data/smrice.yaml --hyp data/hyp.scratch.tiny.yaml \
    --epochs 150 --batch-size 32 --img-size 640 640 --device 0 --name smrice_yolov7_tiny
```

The original run took 4.8 hours on an RTX 3060 (12 GB).

## Repository layout

```
├── weights/smrice_yolov7_tiny_best.pt    trained model (12 MB)
├── cfg/training/yolov7-tiny-smrice.yaml  model config (6 classes)
├── data/smrice.yaml                      dataset paths and class names
├── data/hyp.scratch.tiny.yaml            training hyperparameters
├── dataset/{train,val,test}/labels/      YOLO-format labels
├── dataset/{train,val,test}/images/      empty: add the images here
├── samples/                              2 example images with labels, for a quick test
├── results/                              training log, plots, options
├── models/, utils/                       YOLOv7 source
├── train.py, test.py, detect.py, export.py
└── compare_val.py                        per-image predicted vs actual report
```

## Credits and license

Based on [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7), with these changes:

- `utils/__init__.py`: load YOLOv7 checkpoints on PyTorch 2.6 and later
- `utils/loss.py`: fix a CPU/GPU device mismatch in the OTA losses
- Added `compare_val.py`, `data/smrice.yaml` and `cfg/training/yolov7-tiny-smrice.yaml`

Licensed under GPL-3.0, as is YOLOv7. See [LICENSE.md](LICENSE.md).
