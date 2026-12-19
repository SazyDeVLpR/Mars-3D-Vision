# Mars-3D-Vision
# Deep Learning for Planetary Terrain Classification

M.Tech Deep Learning Project, Dept. of Data Science and AI, IIIT Dharwad (2025–26).
Guide: Dr. Shirshendu Layek.

## Overview
A transfer-learning pipeline that classifies Mars HiRISE image patches into
three terrain classes: `bright_dune`, `crater`, `dark_dune`. A pretrained
MobileNetV3 Small backbone is frozen and only the classifier head is trained.

## Dataset
- 745 training images and 188 test images (about an 80/20 split)
- bright_dune: 124 train / 32 test
- crater: 295 train / 74 test
- dark_dune: 326 train / 82 test
- The dataset is not included in this repo. Place it at
  `data/hirise/{train,test}/<class>/` (PyTorch ImageFolder layout).

## Method
- Images resized to 128×128 and normalized with ImageNet statistics
- Augmentation: random horizontal flip (p=0.5), colour jitter (brightness and contrast 0.2)
- Model: MobileNetV3 Small (ImageNet weights, frozen features) with a new 3-way linear head
- Training: Adam, lr 0.001, batch size 16, 12 epochs, cross-entropy loss, CPU (~1 min)

## Results
| Condition | Accuracy |
|---|---|
| Clean | 96.81% |
| Gaussian blur | 95.21% |
| Brightness -50% | 95.74% |
| Gaussian noise (σ=0.1) | 28.72% |

The model is robust to blur and darkening but fragile under additive noise.

## Repository structure
- `notebooks/`: full pipeline notebook
- `report/`: LaTeX source, PDF report and figures
- `docs/`: markdown version of the pipeline

## Usage
pip install -r requirements.txt
jupyter notebook notebooks/<notebook_name>.ipynb

## Future work
Noise augmentation, denoising preprocessing, fine-tuning more backbone layers,
a ResNet-18 comparison, and Grad-CAM visualization.
