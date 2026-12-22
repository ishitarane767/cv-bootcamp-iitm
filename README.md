# Computer Vision Bootcamp — Edge Detection, CNNs, U-Net & YOLO

> Four computer-vision exercises, from classical edge detection to deep segmentation and real-time detection.

## Context & attribution
- My submissions for the **IITM 15.0 Computer Vision Bootcamp** (2026). The original shared submissions repository, with all participants' work, is preserved in [my fork](https://github.com/ishitarane767/IITM15.0-CV-Camp).
- The task statements were set by the bootcamp organisers. The notebooks here are my own work, with one exception: notebook 02 follows the official [PyTorch CIFAR-10 "Training a Classifier" tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html), whose network and training/evaluation loop it reuses.
- Datasets: CIFAR-10 and the Kaggle Data Science Bowl 2018. Detection uses Ultralytics YOLOv8 pretrained weights.

## Notebooks
| Notebook | Task | Method | Result (from outputs) |
|---|---|---|---|
| `notebooks/01_edge_detection.ipynb` | Edge detection | Sobel, Scharr and Canny in OpenCV, compared visually | qualitative comparison plots |
| `notebooks/02_cifar10_cnn.ipynb` | Image classification | Small CNN on CIFAR-10, SGD, 5 epochs (PyTorch tutorial) | **60%** test accuracy (10,000 images) |
| `notebooks/03_nuclei_segmentation_unet.ipynb` | Nucleus segmentation | U-Net trained for 20 epochs on DSB 2018 | loss 1.04 → 0.32; predicted masks plotted on 65 test images |
| `notebooks/04_survivor_detection_yolo.ipynb` | Person/survivor detection in video | YOLOv8-m person class with tracking at 1280 px (confidence 0.20), confirmed-survivor filter, annotated video + CSV | 341 frames processed, **89 confirmed survivors** |

## Repository structure
```
notebooks/
  01_edge_detection.ipynb
  02_cifar10_cnn.ipynb
  03_nuclei_segmentation_unet.ipynb
  04_survivor_detection_yolo.ipynb
README.md
```

## Getting started
Open the notebooks in Google Colab (GPU recommended).
- Notebook 03 downloads data via the Kaggle API and reads the token from **Colab Secrets** (`KAGGLE_API_TOKEN`; add it under the 🔑 panel). Never paste the token into a cell.
- Notebook 04 asks you to upload an input video (`yolo_input.mp4`).
```bash
pip install torch torchvision opencv-python ultralytics kaggle
```

## Limitations & next steps
- U-Net: report Dice/IoU on held-out masks, not just loss.
- YOLO: evaluate against ground-truth annotations (precision/recall) and measure how reliably the tracker counts.

## Tech stack
PyTorch · torchvision · OpenCV · Ultralytics YOLOv8 · SciPy · Matplotlib
