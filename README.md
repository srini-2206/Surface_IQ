# SurfaceIQ — Explainable AI for Industrial Surface Defect Classification

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-red?logo=streamlit)](https://surfaceiq-fda9zgzwgku4tvhsz8khdm.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit)](https://streamlit.io/)
## Application Screenshots

### 1. Application Interface
![SurfaceIQ Application Interface](screenshots/app_interface.png)

### 2. Image Inspection
![SurfaceIQ Image Inspection](screenshots/image_inspection.png)

### 3. CNN Prediction
![SurfaceIQ Prediction Results](screenshots/prediction.png)

### 4. Grad-CAM Visualization
![SurfaceIQ Grad-CAM Results](screenshots/Grad_cam_visulaisation_results.png)

**SurfaceIQ** is a deep learning-based industrial surface defect classification system that uses a Convolutional Neural Network (CNN) to identify six types of steel surface defects.

Beyond classification, SurfaceIQ integrates **Grad-CAM (Gradient-weighted Class Activation Mapping)** to provide visual explanations of model predictions by highlighting image regions that contribute to the predicted class.

The application combines automated defect classification, prediction score visualization, and explainable AI in an interactive Streamlit interface.

## Live Demo

**Try SurfaceIQ:**  
https://surfaceiq-fda9zgzwgku4tvhsz8khdm.streamlit.app/

## Problem Statement

Surface defects in steel manufacturing can affect product quality, reliability, and production efficiency.

Traditional inspection methods often require manual examination, which can be time-consuming and dependent on human expertise.

SurfaceIQ explores deep learning as an approach to preliminary automated classification of steel surface defects. It also incorporates visual explainability to help users understand which image regions influenced the CNN's prediction.

## Defect Categories

The model identifies six categories from the NEU Surface Defect Database.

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

### CNN architecture

1. Input layer — 128 × 128 × 3.
2. Convolutional layer — 32 filters, ReLU activation.
3. Max Pooling layer.
4. Convolutional layer — 64 filters, ReLU activation.
5. Max Pooling layer.
6. Convolutional layer — 128 filters, ReLU activation.
7. Max Pooling layer.
8. Flatten layer.
9. Dense layer — 128 neurons, ReLU activation.
10. Dropout layer — 0.5.
11. Output layer — 6 neurons, Softmax activation.

### Training configuration

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Image Size | 128 × 128 |
| Batch Size | 16 |
| Output Classes | 6 |
| Model Checkpointing | Used |
| Early Stopping | Used |

## Dataset

The project uses the **NEU Surface Defect Database (NEU-DET)**.

### Dataset distribution

| Split | Images |
|---|---:|
| Training | 1,440 |
| Validation | 360 |
| Total | 1,800 |

Each of the six defect categories contains:

- 240 training images.
- 60 validation images.

### Preprocessing

- Images resized to 128 × 128 pixels.
- Images converted to numerical arrays.
- Pixel values normalized to the range 0–1.
- RGB image input used by the CNN.

## Model Performance

The selected CNN model achieved the following results on the validation dataset:

| Metric | Result |
|---|---:|
| Validation Accuracy | **92.50%** |
| Validation Loss | 0.1612 |
| Correct Predictions | 333 / 360 |

**Evaluation note:** These results represent performance on the NEU-DET validation dataset. They do not establish equivalent performance on unseen real-world industrial images.

Further evaluation using independent datasets is required before considering industrial deployment.

## Explainable AI — Grad-CAM

SurfaceIQ integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to visually explain CNN predictions.

A CNN can produce a predicted class without directly showing which parts of an image influenced its decision. Grad-CAM helps address this interpretability limitation.

### How Grad-CAM works

1. The uploaded image is passed through the trained CNN.
2. The model produces class scores.
3. Gradients of the selected class score are calculated with respect to the final convolutional layer.
4. The gradients are used to assign importance weights to feature maps.
5. A heatmap is generated to highlight influential image regions.
6. The heatmap is resized and overlaid on the original image.

### Grad-CAM visualizations

SurfaceIQ provides two visual outputs:

- **Activation Heatmap:** Displays the regions that contributed to the selected class prediction.
- **Grad-CAM Overlay:** Combines the heatmap with the original steel surface image for easier visual interpretation.

Grad-CAM is an explanatory visualization, not a segmentation mask. Highlighted regions should not be interpreted as definitive defect boundaries or proof of the physical cause of a defect.

## Application Features

- Upload and preview steel surface images.
- Automated classification into six defect categories.
- Predicted defect category display.
- Model score visualization for all six classes.
- Low-confidence warning.
- Grad-CAM activation heatmap.
- Grad-CAM overlay visualization.
- Image-specific prediction and explanation handling.
- Interactive dark-themed Streamlit interface.
- Online deployment through Streamlit Community Cloud.

## Application Workflow

1. Upload a steel surface image.
2. The application preprocesses the image.
3. The trained CNN predicts the defect category.
4. The application displays the predicted class and class scores.
5. Select the Grad-CAM explanation option.
6. View the activation heatmap and Grad-CAM overlay.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| TensorFlow / Keras | CNN development and inference |
| NumPy | Numerical operations |
| Pillow | Image processing |
| Streamlit | Web application |
| Git & GitHub | Version control |
| Google Colab | Model training |
| Grad-CAM | Model explainability |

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
- Grad-CAM visualizations explain influential image regions but do not provide definitive defect segmentation.
- The application is intended for preliminary classification and educational demonstration, not as a replacement for professional industrial inspection.

## Future Improvements

- Improve classification performance across visually similar defect categories.
- Explore transfer learning using pretrained CNN architectures.
- Expand the dataset with more diverse industrial images.
- Evaluate the model on independent real-world datasets.
- Explore model optimization for faster inference.
- Investigate additional explainability techniques.

## Author

**Srinidhi**

GitHub: https://github.com/srini-2206

---

*SurfaceIQ — Combining Deep Learning and Explainable AI for Industrial Quality Inspection.*
