
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image
from pathlib import Path


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CIFAR Vision | AI Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. PATHS AND CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "final_cnn_model.keras"

CLASS_NAMES = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

TEST_ACCURACY = 83.23


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F6F8FC;
    color: #18213A;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E8ECF4;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #18213A;
    margin-bottom: 8px;
}

.subtitle {
    color: #78839B;
    font-size: 14px;
    line-height: 1.8;
    margin-bottom: 25px;
}

.section-title {
    color: #18213A;
    font-size: 21px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}

.hero-banner {
    background: linear-gradient(120deg, #273C9B, #536DFE);
    border-radius: 20px;
    padding: 32px;
    color: white;
    margin-bottom: 25px;
}

.hero-banner h2 {
    color: white;
    font-size: 27px;
    font-weight: 800;
}

.hero-banner p {
    color: #E5E9FF;
    font-size: 14px;
    line-height: 1.9;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E8ECF4;
    border-radius: 15px;
    padding: 19px;
    box-shadow: 0 3px 12px rgba(30, 45, 80, 0.03);
}

div[data-testid="stMetricLabel"] {
    color: #78839B;
}

div[data-testid="stMetricValue"] {
    color: #4058D8;
    font-weight: 800;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-color: #E8ECF4;
    border-radius: 16px;
}

[data-testid="stFileUploader"] {
    background: white;
    border: 1.5px dashed #B8C4FF;
    border-radius: 15px;
    padding: 16px;
}

.stButton > button {
    background: #536DFE;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 44px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #4058D8;
    color: white;
    border: none;
}

[data-testid="stDataFrame"] {
    border: 1px solid #E8ECF4;
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #98A1B4;
    font-size: 12px;
    padding-top: 25px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. MODEL LOADING
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


# =====================================================
# 5. REUSABLE FUNCTIONS
# =====================================================

def page_header(title, subtitle):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


def section_title(title):

    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🧠 CIFAR VISION")

    st.caption("INTELLIGENT IMAGE CLASSIFICATION")

    st.divider()

    st.markdown("### WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Image Prediction",
            "About Dataset"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### MODEL INFORMATION")

    st.markdown("**Architecture**")
    st.write("Convolutional Neural Network")

    st.markdown("**Input Dimensions**")
    st.write("32 × 32 × 3")

    st.markdown("**Test Accuracy**")
    st.metric("Accuracy", "83.23%")

    st.divider()

    st.caption("CIFAR-10 Image Classification Project")


# =====================================================
# 7. OVERVIEW PAGE
# =====================================================

if page == "Overview":

    page_header(
        "CIFAR-10 Classification",
        "An overview of the image recognition system and its performance."
    )

    st.markdown("""
    <div class="hero-banner">
        <p style="font-size:11px;letter-spacing:2px;">
            COMPUTER VISION · DEEP LEARNING
        </p>
        <h2>Intelligent Image Recognition</h2>
        <p>
            A Convolutional Neural Network designed to recognize
            and classify images into ten different object categories.
            Explore the model, its performance and the dataset.
        </p>
    </div>
    """, unsafe_allow_html=True)

    section_title("Project at a Glance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test Accuracy", "83.23%")
    c2.metric("Training Images", "50,000")
    c3.metric("Test Images", "10,000")
    c4.metric("Image Classes", "10")

    section_title("About the Project")

    with st.container(border=True):

        st.markdown("### Project Objective")

        st.write(
            "The objective of this project is to develop an image "
            "classification system using a Convolutional Neural Network. "
            "The model learns visual patterns from CIFAR-10 images "
            "and predicts which of ten categories an image belongs to."
        )

    section_title("Project Workflow")

    workflow = [
        ("01", "Data Loading", "Load the CIFAR-10 image dataset."),
        ("02", "Preprocessing", "Normalize image pixels and prepare labels."),
        ("03", "Model Training", "Train the CNN using training images."),
        ("04", "Evaluation", "Evaluate the model using test images."),
        ("05", "Prediction", "Classify new images using the trained model.")
    ]

    for number, title, description in workflow:

        with st.container(border=True):

            col1, col2 = st.columns([1, 8])

            with col1:
                st.markdown(f"### :blue[{number}]")

            with col2:
                st.markdown(f"**{title}**")
                st.caption(description)

    section_title("CNN Architecture")

    architecture = [
        ("Input Layer", "32 × 32 × 3"),
        ("Convolutional Layers", "Visual feature extraction"),
        ("Batch Normalization", "Training stabilization"),
        ("Max Pooling", "Spatial dimension reduction"),
        ("Dropout", "Regularization"),
        ("Fully Connected Layer", "Feature classification"),
        ("Softmax Output", "10 class probabilities")
    ]

    for start in range(0, len(architecture), 2):

        cols = st.columns(2)

        for j, col in enumerate(cols):

            index = start + j

            if index < len(architecture):

                name, detail = architecture[index]

                with col:
                    with st.container(border=True):
                        st.markdown(f"**{name}**")
                        st.caption(detail)

    # FIXED: Display 10 classes safely in two rows

    section_title("Recognized Categories")

    for start in range(0, len(CLASS_NAMES), 5):

        cols = st.columns(5)

        for j, name in enumerate(CLASS_NAMES[start:start + 5]):

            with cols[j]:

                with st.container(border=True):

                    st.markdown(
                        f"<div style='text-align:center;color:#4058D8;"
                        f"font-weight:700;'>{name}</div>",
                        unsafe_allow_html=True
                    )


# =====================================================
# 8. IMAGE PREDICTION PAGE
# =====================================================

elif page == "Image Prediction":

    page_header(
        "Image Recognition Studio",
        "Upload an image and discover what the CNN model recognizes."
    )

    section_title("Upload Your Image")

    uploaded_file = st.file_uploader(
        "Drag and drop an image here, or browse your files",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Supported formats: JPG, JPEG, PNG and BMP."
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns([1.05, 0.95], gap="large")

        with left:

            section_title("Preview")

            st.image(
                image,
                use_container_width=True
            )

            st.caption(
                f"Image dimensions: {image.width} × {image.height} pixels"
            )

        with right:

            section_title("Classification")

            with st.container(border=True):

                st.markdown("### Ready to analyze")

                st.write(
                    "The CNN model will process your image and "
                    "estimate its most likely category."
                )

            if st.button(
                "✦  Analyze Image",
                use_container_width=True
            ):

                try:

                    with st.spinner("Loading model and analyzing image..."):

                        model = load_model()

                        resized = image.resize((32, 32))

                        image_array = np.array(
                            resized
                        ).astype("float32") / 255.0

                        image_array = np.expand_dims(
                            image_array,
                            axis=0
                        )

                        prediction = model.predict(
                            image_array,
                            verbose=0
                        )[0]

                        predicted_index = int(np.argmax(prediction))

                        predicted_class = CLASS_NAMES[predicted_index]

                        confidence = float(
                            prediction[predicted_index] * 100
                        )

                        st.session_state["prediction"] = prediction
                        st.session_state["predicted_class"] = predicted_class
                        st.session_state["confidence"] = confidence
                        st.session_state["image_name"] = uploaded_file.name

                except Exception as error:

                    st.error(f"Prediction failed: {error}")

        if (
            "prediction" in st.session_state
            and st.session_state.get("image_name") == uploaded_file.name
        ):

            predictions = st.session_state["prediction"]

            predicted_class = st.session_state["predicted_class"]

            confidence = st.session_state["confidence"]

            st.divider()

            section_title("Prediction Results")

            result_col, table_col = st.columns([1, 1])

            with result_col:

                with st.container(border=True):

                    st.caption("PREDICTED CATEGORY")

                    st.markdown(
                        f"<h1 style='text-align:center;color:#4058D8;'>"
                        f"{predicted_class}</h1>",
                        unsafe_allow_html=True
                    )

                    st.caption("MODEL CONFIDENCE")

                    st.markdown(
                        f"<h2 style='text-align:center;color:#169B72;'>"
                        f"{confidence:.2f}%</h2>",
                        unsafe_allow_html=True
                    )

            with table_col:

                with st.container(border=True):

                    st.markdown("### Top Predictions")

                    probability_df = pd.DataFrame({
                        "Class": CLASS_NAMES,
                        "Probability": predictions * 100
                    }).sort_values(
                        "Probability",
                        ascending=False
                    ).head(5)

                    st.dataframe(
                        probability_df.style.format({
                            "Probability": "{:.2f}%"
                        }),
                        use_container_width=True,
                        hide_index=True
                    )

            section_title("Class Probability Distribution")

            chart_df = pd.DataFrame({
                "Class": CLASS_NAMES,
                "Probability (%)": predictions * 100
            }).set_index("Class")

            st.bar_chart(
                chart_df,
                horizontal=True
            )

            st.caption(
                "The confidence score is a predicted probability, "
                "not a guarantee of correctness. The model was trained "
                "on 32 × 32 CIFAR-10 images."
            )

    else:

        with st.container(border=True):

            st.markdown("### Your image goes here")

            st.write(
                "Upload an image to begin the classification process."
            )


# =====================================================
# 9. ABOUT DATASET PAGE
# =====================================================

elif page == "About Dataset":

    page_header(
        "Dataset Explorer",
        "Explore the structure, categories and preprocessing of CIFAR-10."
    )

    st.markdown("""
    <div class="hero-banner">
        <p style="font-size:11px;letter-spacing:2px;">
            DATASET OVERVIEW
        </p>
        <h2>Understanding CIFAR-10</h2>
        <p>
            CIFAR-10 contains 60,000 color images across ten
            different object categories. Each image has a resolution
            of 32 × 32 pixels.
        </p>
    </div>
    """, unsafe_allow_html=True)

    section_title("Dataset Statistics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Images", "60,000")
    c2.metric("Training Images", "50,000")
    c3.metric("Testing Images", "10,000")
    c4.metric("Image Resolution", "32 × 32")

    section_title("Dataset Split")

    split1, split2 = st.columns(2)

    with split1:

        with st.container(border=True):

            st.caption("TRAINING DATA")

            st.markdown(
                "<h2 style='color:#536DFE;'>50,000</h2>",
                unsafe_allow_html=True
            )

            st.write("83.33% of the complete dataset")

    with split2:

        with st.container(border=True):

            st.caption("TESTING DATA")

            st.markdown(
                "<h2 style='color:#169B72;'>10,000</h2>",
                unsafe_allow_html=True
            )

            st.write("16.67% of the complete dataset")

    section_title("Class Distribution")

    distribution_df = pd.DataFrame({
        "Class": CLASS_NAMES,
        "Training Images": [5000] * 10,
        "Testing Images": [1000] * 10
    })

    st.bar_chart(
        distribution_df.set_index("Class"),
        horizontal=True
    )

    st.dataframe(
        distribution_df,
        use_container_width=True,
        hide_index=True
    )

    section_title("Dataset Categories")

    descriptions = [
        "Airplanes and aircraft",
        "Cars and automobiles",
        "Bird species",
        "Cats",
        "Deer",
        "Dogs",
        "Frogs",
        "Horses",
        "Ships and boats",
        "Trucks"
    ]

    for start in range(0, len(CLASS_NAMES), 2):

        cols = st.columns(2)

        for j, name in enumerate(CLASS_NAMES[start:start + 2]):

            index = start + j

            with cols[j]:

                with st.container(border=True):

                    st.markdown(f"**{name}**")

                    st.caption(descriptions[index])

                    st.caption("6,000 images")

    section_title("Data Preprocessing")

    preprocessing = [
        (
            "Image Dimensions",
            "32 × 32 × 3",
            "RGB color format"
        ),
        (
            "Pixel Normalization",
            "0 to 1",
            "Pixel values divided by 255"
        ),
        (
            "Label Encoding",
            "One-Hot Encoding",
            "10 output categories"
        ),
        (
            "Data Splitting",
            "40,000 / 10,000 / 10,000",
            "Training / Validation / Testing"
        )
    ]

    for start in range(0, len(preprocessing), 2):

        cols = st.columns(2)

        for j, col in enumerate(cols):

            index = start + j

            if index < len(preprocessing):

                title, value, description = preprocessing[index]

                with col:

                    with st.container(border=True):

                        st.markdown(f"**{title}**")

                        st.markdown(
                            f"<h3 style='color:#4058D8;'>{value}</h3>",
                            unsafe_allow_html=True
                        )

                        st.caption(description)


# =====================================================
# 10. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        CIFAR VISION · IMAGE CLASSIFICATION SYSTEM<br>
        Built with Streamlit, TensorFlow and CNN
    </div>
    """,
    unsafe_allow_html=True
)
