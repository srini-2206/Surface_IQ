
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import hashlib

from PIL import Image
from pathlib import Path


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SurfaceIQ | Industrial Defect Classification",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# 2. CONSTANTS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_cnn_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

IMG_SIZE = (128, 128)
LOW_CONFIDENCE_THRESHOLD = 70.0

LAST_CONV_LAYER = "conv2d_2"


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --background: #081426;
    --surface: #102139;
    --surface-light: #142B46;
    --border: #233C59;
    --primary: #3B82F6;
    --cyan: #38BDF8;
    --text: #F8FAFC;
    --muted: #94A3B8;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Header */

.navbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 0 24px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 45px;
}

.brand {
    font-size: 21px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.7px;
}

.brand span {
    color: var(--cyan);
}

.nav-label {
    color: var(--muted);
    font-size: 12px;
    letter-spacing: 1px;
}

/* Hero */

.hero-tag {
    display: inline-block;
    color: #7DD3FC;
    background: #102B49;
    border: 1px solid #245078;
    border-radius: 30px;
    padding: 7px 13px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.3px;
}

.hero-title {
    color: #F8FAFC;
    font-size: clamp(30px, 4vw, 46px);
    font-weight: 800;
    line-height: 1.18;
    letter-spacing: -1.7px;
    margin-top: 18px;
}

.hero-description {
    color: var(--muted);
    font-size: 15px;
    line-height: 1.8;
    max-width: 700px;
    margin-top: 14px;
}

/* Section titles */

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 5px;
}

.section-description {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 20px;
}

/* Upload area */

[data-testid="stFileUploader"] {
    background: #0F2037;
    border: 1px dashed #355779;
    border-radius: 14px;
    padding: 14px;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--cyan);
}

/* Images */

[data-testid="stImage"] img {
    border-radius: 13px;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(100deg, #2563EB, #0284C7);
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 45px;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(100deg, #1D4ED8, #0369A1);
    color: white;
    border: none;
    box-shadow: 0 5px 20px rgba(37, 99, 235, 0.22);
}

.stButton > button:focus {
    color: white;
    border: 1px solid var(--cyan);
}

/* Result card */

.result-card {
    background: linear-gradient(145deg, #142E4D, #0E2037);
    border: 1px solid #315A82;
    border-radius: 16px;
    padding: 25px;
    margin-top: 12px;
}

.result-eyebrow {
    font-size: 10px;
    color: #7DD3FC;
    font-weight: 700;
    letter-spacing: 1.5px;
}

.result-class {
    font-size: 30px;
    color: #FFFFFF;
    font-weight: 800;
    margin-top: 12px;
    text-transform: capitalize;
}

.result-score {
    font-size: 36px;
    font-weight: 800;
    color: #38BDF8;
    margin-top: 8px;
}

/* Grad-CAM information card */

.explanation-card {
    background: linear-gradient(145deg, #142E4D, #0E2037);
    border: 1px solid #315A82;
    border-radius: 14px;
    padding: 20px;
    margin-top: 12px;
    color: #CBD5E1;
    font-size: 13px;
    line-height: 1.8;
}

/* Probability bars */

div[data-testid="stProgressBar"] {
    background: #203751;
    border-radius: 20px;
}

div[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #2563EB, #38BDF8);
    border-radius: 20px;
}

/* Alerts */

.stAlert {
    border-radius: 10px;
}

/* Dividers */

hr {
    border-color: var(--border);
}

/* Footer */

.footer {
    color: #64748B;
    font-size: 11px;
    text-align: center;
    line-height: 1.8;
    padding: 18px 0 5px 0;
}

/* Mobile */

@media (max-width: 768px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero-title {
        font-size: 31px;
    }

    .navbar {
        margin-bottom: 30px;
    }

    .result-class {
        font-size: 24px;
    }

}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. LOAD CNN MODEL AND CLASS NAMES
# =========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_class_names():

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH.name}"
        )

    with open(CLASS_NAMES_PATH, "r") as file:
        names = json.load(file)

    if not isinstance(names, list) or len(names) != 6:
        raise ValueError(
            "Expected exactly six class names in class_names.json."
        )

    return names


try:

    model = load_model()
    class_names = load_class_names()

except Exception as error:

    st.error(
        f"Application initialization failed: {error}"
    )

    st.stop()


# =========================================================
# 5. IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image):

    resized_image = image.resize(IMG_SIZE)

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =========================================================
# 6. CNN PREDICTION
# =========================================================

def predict_defect(image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    if len(predictions) != len(class_names):
        raise ValueError(
            "Model output does not match the six class labels."
        )

    predicted_index = int(
        np.argmax(predictions)
    )

    return {
        "predicted_class": class_names[predicted_index],
        "predicted_index": predicted_index,
        "confidence": float(
            predictions[predicted_index]
        ) * 100,
        "probabilities": predictions
    }


# =========================================================
# 7. GRAD-CAM MODEL
# =========================================================

@st.cache_resource
def load_gradcam_model():

    # Build model before accessing intermediate outputs
    dummy_input = tf.zeros(
        (1, IMG_SIZE[0], IMG_SIZE[1], 3)
    )

    _ = model(dummy_input, training=False)

    gradcam_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(LAST_CONV_LAYER).output,
            model.outputs[0]
        ]
    )

    return gradcam_model


# =========================================================
# 8. GENERATE GRAD-CAM
# =========================================================

def generate_gradcam(image, predicted_index):

    processed_image = preprocess_image(image)

    gradcam_model = load_gradcam_model()

    input_tensor = tf.convert_to_tensor(
        processed_image,
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = gradcam_model(
            input_tensor,
            training=False
        )

        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError(
            "Unable to calculate Grad-CAM gradients."
        )

    # Average gradients over spatial dimensions
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    # Extract feature maps
    conv_outputs = conv_outputs[0]

    pooled_gradients = pooled_gradients[0]

    # Weight feature maps using gradients
    weighted_features = (
        conv_outputs * pooled_gradients
    )

    heatmap = tf.reduce_sum(
        weighted_features,
        axis=-1
    )

    # Keep positive contributions
    heatmap = tf.nn.relu(heatmap)

    # Normalize heatmap
    max_value = tf.reduce_max(heatmap)

    heatmap = heatmap / (
        max_value + tf.keras.backend.epsilon()
    )

    heatmap = heatmap.numpy()

    # Resize heatmap to original image size
    heatmap_image = Image.fromarray(
        np.uint8(heatmap * 255)
    )

    heatmap_image = heatmap_image.resize(
        image.size,
        Image.Resampling.BILINEAR
    )

    heatmap = np.asarray(
        heatmap_image,
        dtype=np.float32
    ) / 255.0

    # Generate Jet-style colour map
    red = np.clip(
        1.5 - np.abs(4 * heatmap - 3),
        0,
        1
    )

    green = np.clip(
        1.5 - np.abs(4 * heatmap - 2),
        0,
        1
    )

    blue = np.clip(
        1.5 - np.abs(4 * heatmap - 1),
        0,
        1
    )

    colored_heatmap = np.stack(
        [red, green, blue],
        axis=-1
    )

    colored_heatmap = np.uint8(
        colored_heatmap * 255
    )

    # Original image
    original = np.asarray(
        image,
        dtype=np.float32
    )

    # Overlay heatmap on original image
    overlay = (
        0.35 * original +
        0.65 * colored_heatmap
    )

    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)

    return (
        Image.fromarray(colored_heatmap),
        Image.fromarray(overlay)
    )


# =========================================================
# 9. HEADER
# =========================================================

st.markdown("""
<div class="navbar">

    <div class="brand">
        Surface<span>IQ</span>
    </div>

    <div class="nav-label">
        INDUSTRIAL AI · QUALITY INSPECTION
    </div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 10. HERO SECTION
# =========================================================

st.markdown("""
<div class="hero-tag">
    AI-POWERED SURFACE INSPECTION
</div>

<div class="hero-title">
    Intelligent Steel Surface<br>
    Defect Classification
</div>

<div class="hero-description">
    Analyze steel surface images using a Convolutional Neural
    Network. Identify defect categories and explore model
    predictions through an intuitive inspection interface.
</div>
""", unsafe_allow_html=True)

st.write("")
st.write("")
st.divider()


# =========================================================
# 11. INSPECTION SECTION
# =========================================================

st.markdown(
    '<div class="section-title">Image Inspection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Upload a steel surface image to begin automated classification.'
    '</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload steel surface image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG."
)


# =========================================================
# 12. IMAGE VALIDATION AND DISPLAY
# =========================================================

if uploaded_file is not None:

    image_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    # Reset results when a different image is uploaded
    if st.session_state.get("image_hash") != image_hash:

        st.session_state["image_hash"] = image_hash

        st.session_state.pop(
            "prediction",
            None
        )

        st.session_state.pop(
            "gradcam_result",
            None
        )

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.write("")

        image_col, details_col = st.columns(
            [1.05, 0.95],
            gap="large"
        )

        # Image preview
        with image_col:

            st.markdown(
                '<div class="section-title">Image Preview</div>',
                unsafe_allow_html=True
            )

            st.image(
                image,
                width="stretch"
            )

            st.caption(
                f"Original image: {image.width} × "
                f"{image.height} pixels"
            )

        # Classification button
        with details_col:

            st.markdown(
                '<div class="section-title">Run Classification</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <div style="
                    color:#94A3B8;
                    font-size:13px;
                    line-height:1.8;
                ">
                    The uploaded image will be resized and processed
                    by the trained CNN model to classify the surface
                    into one of six defect categories.
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            if st.button(
                "Analyze Surface Image",
                width="stretch",
                key="analyze_button"
            ):

                with st.spinner(
                    "Analyzing image with the CNN model..."
                ):

                    prediction_result = predict_defect(
                        image
                    )

                    st.session_state["prediction"] = (
                        prediction_result
                    )

                    st.session_state.pop(
                        "gradcam_result",
                        None
                    )

        # =================================================
        # 13. PREDICTION RESULTS
        # =================================================

        if "prediction" in st.session_state:

            result = st.session_state["prediction"]

            predicted_class = result["predicted_class"]

            predicted_index = result["predicted_index"]

            confidence = result["confidence"]

            probabilities = result["probabilities"]

            st.write("")
            st.divider()

            st.markdown(
                '<div class="section-title">'
                'Classification Results'
                '</div>',
                unsafe_allow_html=True
            )

            # Prediction result card
            st.markdown(
                f"""
                <div class="result-card">

                    <div class="result-eyebrow">
                        PREDICTED DEFECT CATEGORY
                    </div>

                    <div class="result-class">
                        {predicted_class.replace('_', ' ')}
                    </div>

                    <br>

                    <div class="result-eyebrow">
                        MODEL CONFIDENCE SCORE
                    </div>

                    <div class="result-score">
                        {confidence:.2f}%
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )

            if confidence < LOW_CONFIDENCE_THRESHOLD:

                st.warning(
                    "The model has relatively low confidence "
                    "in this prediction. Manual inspection is recommended."
                )

            # =================================================
            # 14. CLASS-WISE PROBABILITY ANALYSIS
            # =================================================

            st.write("")
            st.write("")

            st.markdown(
                '<div class="section-title">'
                'Class-wise Probability Analysis'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-description">'
                'Comparison of the model scores across all six defect classes.'
                '</div>',
                unsafe_allow_html=True
            )

            sorted_indices = np.argsort(
                probabilities
            )[::-1]

            for index in sorted_indices:

                label = class_names[index].replace(
                    "_", " "
                ).title()

                score = float(
                    probabilities[index]
                )

                left, right = st.columns(
                    [4, 1]
                )

                with left:

                    st.markdown(
                        f"**{label}**"
                    )

                with right:

                    st.markdown(
                        f"""
                        <div style="
                            text-align:right;
                            color:#7DD3FC;
                            font-weight:600;
                        ">
                            {score * 100:.2f}%
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.progress(score)

            st.caption(
                "These scores represent the CNN model's softmax outputs. "
                "They should not be interpreted as independently calibrated "
                "real-world probabilities."
            )

            # =================================================
            # 15. GRAD-CAM EXPLANATION SECTION
            # =================================================

            st.write("")
            st.divider()

            st.markdown(
                '<div class="section-title">'
                'Visual Explanation'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-description">'
                'Explore which image regions contribute positively '
                'to the selected CNN prediction using Grad-CAM.'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <div class="explanation-card">
                    Grad-CAM (Gradient-weighted Class Activation Mapping)
                    creates a visual heatmap from the CNN's final
                    convolutional layer. It highlights image regions
                    that contribute positively to the selected class score.
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            if st.button(
                "Explain Prediction with Grad-CAM",
                width="stretch",
                key="gradcam_button"
            ):

                try:

                    with st.spinner(
                        "Generating Grad-CAM visualization..."
                    ):

                        heatmap_image, overlay_image = generate_gradcam(
                            image,
                            predicted_index
                        )

                        st.session_state["gradcam_result"] = {
                            "heatmap": heatmap_image,
                            "overlay": overlay_image
                        }

                except Exception as error:

                    st.error(
                        f"Unable to generate Grad-CAM: {error}"
                    )

            # Display Grad-CAM results
            if "gradcam_result" in st.session_state:

                gradcam_result = st.session_state[
                    "gradcam_result"
                ]

                st.write("")

                st.markdown(
                    '<div class="section-title">'
                    'Grad-CAM Visualization Results'
                    '</div>',
                    unsafe_allow_html=True
                )

                heatmap_col, overlay_col = st.columns(
                    2,
                    gap="large"
                )

                with heatmap_col:

                    st.markdown(
                        "**Activation Heatmap**"
                    )

                    st.image(
                        gradcam_result["heatmap"],
                        width="stretch"
                    )

                    st.caption(
                        "Colour representation of positive "
                        "class-related activation strength."
                    )

                with overlay_col:

                    st.markdown(
                        "**Grad-CAM Overlay**"
                    )

                    st.image(
                        gradcam_result["overlay"],
                        width="stretch"
                    )

                    st.caption(
                        "Heatmap blended with the original steel image."
                    )

                st.info(
                    "Grad-CAM is a model explanation visualization, "
                    "not a defect segmentation mask. Highlighted regions "
                    "do not prove the physical location or cause of a defect."
                )

            # =================================================
            # 16. CLEAR CURRENT INSPECTION
            # =================================================

            st.write("")
            st.divider()

            if st.button(
                "Clear Current Inspection",
                width="stretch",
                key="clear_button"
            ):

                st.session_state.pop(
                    "prediction",
                    None
                )

                st.session_state.pop(
                    "gradcam_result",
                    None
                )

                st.session_state.pop(
                    "image_hash",
                    None
                )

                st.rerun()

    except Exception as error:

        st.error(
            f"Unable to process the uploaded image: {error}"
        )

else:

    st.info(
        "Upload a steel surface image to start the inspection."
    )


# =========================================================
# 17. ABOUT THE PROJECT
# =========================================================

st.write("")
st.divider()

st.markdown(
    '<div class="section-title">About This Project</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div style="
    background:#102139;
    border:1px solid #233C59;
    border-radius:14px;
    padding:22px;
    line-height:1.9;
    color:#B8C7D9;
    font-size:13px;
">

This project uses a
<b style="color:#F8FAFC;">
Convolutional Neural Network (CNN)
</b>
to classify industrial steel surface images into six defect categories.

The model is trained using the
<b style="color:#7DD3FC;">
NEU Surface Defect Database (NEU-DET)
</b>
and processes images resized to 128 × 128 pixels.

The system provides a predicted defect category,
class-wise model output scores and Grad-CAM visualizations
to support visual quality inspection.

</div>
""", unsafe_allow_html=True)


# =========================================================
# 18. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    SurfaceIQ · AI-Powered Industrial Surface Inspection<br>
    CNN Classification and Grad-CAM Visualization
</div>
""", unsafe_allow_html=True)
