# Digit Detection & Recognition – Final Project

## 1. Overview
This project implements a complete **digit detection and recognition system**.  
The system takes a **single RGB image** and outputs:

- Detected digit bounding boxes  
- Predicted digit labels (0–9) with confidence  
- A final image saved in `graded_images/`  
- Works on 5 demo images required by the assignment  

The pipeline uses:

- **MSER region detection**
- **Custom CNN classifier**
- **VGG16 fine-tuned classifier**
- **SVHN dataset** for training, as required

Everything is executed using **run.py**, as specified by the assignment.

---

## 2. Project Structure

```
project_root/
│
├── run.py
├── README.md
├── cv_proj.yml
│
├── checkpoints/
│   ├── custom_cnn.pth
│   └── vgg16_finetuned.pth
│
├── data/
│   ├── svhn/                # auto-downloaded by dataset loader
│   └── demo_images/         # YOU place 5 test images here
│       ├── image1.jpg
│       ├── image2.jpg
│       ├── image3.jpg
│       ├── image4.jpg
│       └── image5.jpg
│
├── graded_images/           # OUTPUT images appear here
│   ├── 1.png
│   ├── 2.png
│   ├── 3.png
│   ├── 4.png
│   └── 5.png
│
└── src/
    ├── dataset.py
    ├── detect.py
    ├── classify.py
    ├── utils.py
    ├── train_custom.py
    ├── train_vgg.py
    └── models/
        ├── custom_cnn.py
        └── vgg_finetune.py
```

---

## 3. Environment Setup

### Create and activate environment
```bash
conda env create -f cv_proj.yml
conda activate cv_proj
```

### Verify installation
```bash
python -V
python -c "import torch; print(torch.__version__)"
```

---

## 4. Training the Models

### A. Train Custom CNN
```bash
python -m src.train_custom --epochs 20 --batch 64 --lr 0.001 --img_size 64 --device cpu
```

Saves checkpoint to:
```
checkpoints/custom_cnn.pth
```

### B. Train Fine-Tuned VGG16
```bash
python -m src.train_vgg --epochs 10 --batch 32 --lr 0.001 --img_size 64 --device cpu
```

Saves checkpoint to:
```
checkpoints/vgg16_finetuned.pth
```

---

## 5. Running the Full Detection + Recognition Pipeline

### Place demo images here:
```
data/demo_images/
```

### Run system:
```bash
python run.py --checkpoint checkpoints/vgg16_finetuned.pth
```

### Output files appear in:
```
graded_images/1.png
graded_images/2.png
graded_images/3.png
graded_images/4.png
graded_images/5.png
```

---

## 6. Pipeline Description

### 1. Detection (detect.py)
- Convert to grayscale
- Apply MSER to find stable text-like regions
- Apply size filtering + aspect ratio filtering
- Perform Non-Max Suppression (NMS)
- Final output: clean bounding boxes

### 2. Classification (classify.py)
For each detected region:
- Crop and pad
- Resize to 64×64
- Normalize
- Forward pass through CNN
- Only keep predictions with confidence > 0.7

### 3. Annotation (utils.py)
Draws:
- Red bounding boxes
- Yellow "label:confidence"
- Saves annotated images

---

## 7. Requirements
- Python 3.8+
- PyTorch 1.10+
- OpenCV
- torchvision
- See `cv_proj.yml` for complete dependencies

---

## 8. Notes
- Ensure demo images are placed in `data/demo_images/` before running
- Model checkpoints must be trained before running inference
- Adjust confidence threshold in `classify.py` if needed
- If GPU, use `--device cuda`