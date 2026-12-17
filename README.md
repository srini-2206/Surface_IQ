# SurfaceIQ — Industrial Surface Defect Classification Using CNN

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-red?logo=streamlit)](https://surfaceiq-fda9zgzwgku4tvhsz8khdm.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit)](https://streamlit.io/)

**SurfaceIQ** is a CNN-based industrial surface defect classification application designed to identify six types of defects in steel surfaces using image processing and deep learning.

The application allows users to upload a steel surface image and receive a predicted defect category along with model confidence scores through a premium Streamlit interface.

## Live Demo

**Try the application:**  
https://surfaceiq-fda9zgzwgku4tvhsz8khdm.streamlit.app/

## Problem Statement

Surface defects in steel manufacturing can affect product quality, reliability, and production efficiency.

Traditional inspection methods often require manual examination, which can be time-consuming and dependent on human expertise.

SurfaceIQ explores the use of Convolutional Neural Networks (CNNs) to automate preliminary visual classification of steel surface defects.

## Defect Categories

The model classifies images into six categories:

| Defect | Description |
|---|---|
| Crazing | Fine crack-like patterns on the surface |
| Inclusion | Foreign material or impurities within the steel |
| Patches | Irregular surface patch patterns |
| Pitted Surface | Small holes or depressions |
| Rolled-in Scale | Scale pressed into the steel surface |
| Scratches | Linear marks or scratches |

## Model Architecture

SurfaceIQ uses a custom-built Convolutional Neural Network (CNN).

The architecture consists of:

1. Input layer — 128 × 128 × 3 image.
2. Convolutional layer — 32 filters with ReLU activation.
3. Max Pooling layer.
4. Convolutional layer — 64 filters with ReLU activation.
5. Max Pooling layer.
6. Convolutional layer — 128 filters with ReLU activation.
7. Max Pooling layer.
8. Flatten layer.
9. Dense layer — 128 neurons with ReLU activation.
10. Dropout layer — 0.5.
11. Output layer — 6 neurons with Softmax activation.

**Training configuration:**
- Optimizer: Adam
- Loss function: Sparse Categorical Crossentropy
- Image size: 128 × 128
- Batch size: 16
- Model checkpointing and early stopping

## Dataset

The project uses the **NEU Surface Defect Database (NEU-DET)**.

Dataset distribution:

| Split | Images |
|---|---:|
| Training | 1,440 |
| Validation | 360 |
| Total | 1,800 |

Each of the six defect categories contains 240 training images and 60 validation images.

Images are resized to 128 × 128 pixels and normalized to the range 0–1.

## Model Performance

The selected CNN model achieved:

| Metric | Result |
|---|---:|
| Validation Accuracy | **92.50%** |
| Validation Loss | 0.1612 |
| Correct Predictions | 333 / 360 |

**Important:** These results represent performance on the NEU-DET validation dataset. They do not establish equivalent accuracy on arbitrary real-world industrial images.

The model also showed difficulty distinguishing some Inclusion samples from Pitted Surface samples. Further testing and improvement are required before any industrial deployment.

## Application Features

- Image upload and preview.
- Automated six-class defect classification.
- Prediction confidence display.
- Individual class score visualization.
- Low-confidence warning.
- Premium dark navy user interface.
- Online access through Streamlit Community Cloud.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| TensorFlow / Keras | CNN development and inference |
| NumPy | Numerical operations |
| Pillow | Image processing |
| Streamlit | Web application |
| Git & GitHub | Version control and project hosting |
| Google Colab | Model training |

## Project Structure

```text
Surface_IQ/
│
├── app.py
├── best_cnn_model.keras
├── class_names.json
├── requirements.txt
├── .gitignore
└── README.md
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/srini-2206/Surface_IQ.git
```

### 2. Navigate into the project

```bash
cd Surface_IQ
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Limitations

- The model was trained and evaluated using the NEU-DET dataset.
- Validation performance may differ on images from other industrial environments.
- Softmax scores are model outputs and are not calibrated probabilities.
- The application is intended for preliminary classification and educational demonstration, not as a replacement for professional industrial inspection.

## Future Improvements

- Improve classification of visually similar defect categories.
- Explore transfer learning with pretrained CNN architectures.
- Expand training data with more diverse industrial images.
- Evaluate performance on independent real-world datasets.
- Explore model explainability using Grad-CAM.

## Author

**Srinidhi**

GitHub: https://github.com/srini-2206

---

*SurfaceIQ — Exploring Deep Learning for Industrial Quality Inspection.*