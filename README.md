# 😷 Real-Time Face Mask Detection System

**Use a webcam to see how a trained MobileNetV2 classifier labels faces in real time.**

[Set up the detector](#-getting-started) · [Model results](#-model-performance) · [Webcam pipeline](#-real-time-detection-details)

## Workflow

```mermaid
flowchart LR
    A["Read webcam frame"] --> B["Find faces with a Haar cascade"]
    B --> C["Resize and normalize each face"]
    C --> D["Classify with MobileNetV2"]
    D --> E["Display label above the confidence cutoff"]
```

## Example walkthrough

After training the model, start the webcam demo. A visible face can receive a green box for **with mask** or a red box for **without mask**. The demo displays labels above its 70% confidence threshold. Press **q** to exit. The documented validation accuracy of 96.94% comes from the dataset evaluation.

## 📊 Model Performance

| Metric | Training | Validation |
|---|---|---|
| Accuracy | 98.61% | 96.94% |
| Loss | 0.0852 | 0.1663 |

---

## 📁 Project Structure

```
face-mask-detection/
├── dataset/
│   ├── with_mask/
│   └── without_mask/
├── mask_model.py           # Model training script
├── tune_model.py           # Hyperparameter tuning script
├── mask_detection.py       # Real-time detection script
├── mask_detector_model.keras  # Saved trained model
└── README.md
```

---

## 🗃️ Dataset

This project uses the **Face Mask Dataset (With and Without Mask)** from Kaggle.

> Raja, B. (2022). *Face Mask Dataset (With and without mask)*. Kaggle. Retrieved June 13, 2025, from [https://www.kaggle.com/datasets/belsonraja/face-mask-dataset-with-and-without-mask](https://www.kaggle.com/datasets/belsonraja/face-mask-dataset-with-and-without-mask)

The dataset contains two categories:
- `with_mask` — Face images of individuals wearing masks
- `without_mask` — Face images of individuals without masks

---

## 🧠 Model Architecture

The model is built on **MobileNetV2** pretrained on ImageNet as the base, with a custom classification head:

- **Base**: MobileNetV2 (last 20 layers unfrozen for fine-tuning)
- **Head**:
  - `AveragePooling2D` (7×7)
  - `Flatten`
  - `Dense(128, activation='relu')` with L2 regularization (λ = 0.01)
  - `Dropout(0.5)`
  - `Dense(2, activation='softmax')`

**Optimizer**: Adam (lr = 1e-5)  
**Loss**: Binary Cross-Entropy  
**Epochs**: 20  
**Batch Size**: 32  

---

## ⚙️ Data Augmentation

To improve generalization, the following augmentations are applied during training:

- Rotation: ±30°
- Zoom: 15%
- Width/Height shift: 20%
- Shear: 20%
- Horizontal flip
- Brightness adjustment: [0.8, 1.2]

---

## 🔍 Hyperparameter Tuning

`tune_model.py` uses **Keras Tuner (RandomSearch)** to search for optimal hyperparameters:

| Hyperparameter | Search Space |
|---|---|
| Dense units | 64 – 256 (step 32) |
| L2 regularization | 1e-2, 1e-3, 1e-4 |
| Dropout rate | 0.3 – 0.6 (step 0.1) |
| Learning rate | 1e-2, 1e-3, 1e-4, 1e-5 |

The tuner runs **10 trials** maximizing `val_accuracy`, and outputs the best hyperparameter configuration.

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install tensorflow opencv-python numpy scikit-learn matplotlib pillow keras-tuner
```

### 1. Prepare the Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/belsonraja/face-mask-dataset-with-and-without-mask) and organize it as:

```
dataset/
├── with_mask/
└── without_mask/
```

### 2. Train the Model

```bash
python mask_model.py
```

This will train the model, display training/validation metrics plots, and save the model as `mask_detector_model.keras`.

### 3. (Optional) Run Hyperparameter Tuning

```bash
python tune_model.py
```

This will search for optimal hyperparameters and print the best configuration found.

### 4. Run Real-Time Detection

```bash
python mask_detection.py
```

This opens your webcam and performs live face mask detection. Detected faces are highlighted with:
- 🟩 **Green box** — Mask detected
- 🟥 **Red box** — No mask detected

Press **`q`** or close the window to exit.

---

## 🖥️ Real-Time Detection Details

The detection pipeline (`mask_detection.py`):

1. Captures video from the default webcam
2. Detects faces using **Haar Cascade** (`haarcascade_frontalface_default.xml`)
3. Preprocesses each detected face (resize to 224×224, MobileNetV2 normalization)
4. Feeds the face into the trained model
5. Displays the prediction label and bounding box if confidence > 70%

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| TensorFlow / Keras | Model training and inference |
| OpenCV | Real-time video capture and face detection |
| NumPy | Array operations |
| scikit-learn | Train/test splitting |
| Matplotlib | Training metrics visualization |
| Pillow | Image loading |
| keras-tuner | Hyperparameter optimization |

---

## 📄 License

This project is for educational and research purposes. Dataset credits to the original author on Kaggle.
