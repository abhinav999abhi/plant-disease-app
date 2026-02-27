import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(to right, #e8f5e9, #ffffff);
    }
    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------
# Page Configuration
# --------------------------
st.set_page_config(
    page_title="AgriSense - Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

# --------------------------
# Load Model
# --------------------------
@st.cache_resource
def load_my_model():
    return load_model(
        "plant_disease_model.keras",
        compile=False
    )

model = load_my_model()
# --------------------------
# Class Names (PlantVillage 38)
# --------------------------
class_names = [
'Apple___Apple_scab','Apple___Black_rot','Apple___Cedar_apple_rust','Apple___healthy',
'Blueberry___healthy',
'Cherry_(including_sour)___Powdery_mildew','Cherry_(including_sour)___healthy',
'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot','Corn_(maize)___Common_rust_',
'Corn_(maize)___Northern_Leaf_Blight','Corn_(maize)___healthy',
'Grape___Black_rot','Grape___Esca_(Black_Measles)','Grape___Leaf_blight_(Isariopsis_Leaf_Spot)','Grape___healthy',
'Orange___Haunglongbing_(Citrus_greening)',
'Peach___Bacterial_spot','Peach___healthy',
'Pepper,_bell___Bacterial_spot','Pepper,_bell___healthy',
'Potato___Early_blight','Potato___Late_blight','Potato___healthy',
'Raspberry___healthy',
'Soybean___healthy',
'Squash___Powdery_mildew',
'Strawberry___Leaf_scorch','Strawberry___healthy',
'Tomato___Bacterial_spot','Tomato___Early_blight','Tomato___Late_blight',
'Tomato___Leaf_Mold','Tomato___Septoria_leaf_spot',
'Tomato___Spider_mites Two-spotted_spider_mite',
'Tomato___Target_Spot','Tomato___Tomato_Yellow_Leaf_Curl_Virus',
'Tomato___Tomato_mosaic_virus','Tomato___healthy'
]

# --------------------------
# Clean Class Name Function
# --------------------------
def clean_class_name(name):
    name = name.replace("___", " - ")
    name = name.replace("_", " ")
    return name

# --------------------------
# Treatment Dictionary (Sample – You Can Expand)
# --------------------------
treatment_dict = {
    "Squash___Powdery_mildew":
        "Apply sulfur-based fungicide or neem oil weekly. "
        "Remove infected leaves. Improve air circulation.",
    # Apple
    "Apple___Apple_scab":
        "Apply fungicides like captan or myclobutanil. Remove fallen infected leaves and improve air circulation.",
    "Apple___Black_rot":
        "Prune infected branches and remove mummified fruits. Apply copper-based fungicide.",
    "Apple___Cedar_apple_rust":
        "Apply fungicide early in the season. Remove nearby cedar hosts if possible.",
    "Apple___healthy":
        "No treatment required. Maintain proper irrigation and fertilization.",

    # Blueberry
    "Blueberry___healthy":
        "No treatment needed. Ensure acidic soil and proper drainage.",

    # Cherry
    "Cherry_(including_sour)___Powdery_mildew":
        "Spray sulfur or neem oil weekly. Improve air circulation and avoid overhead watering.",
    "Cherry_(including_sour)___healthy":
        "No treatment required. Maintain regular pruning.",

    # Corn
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot":
        "Apply fungicide and rotate crops. Remove crop debris after harvest.",
    "Corn_(maize)___Common_rust_":
        "Use resistant varieties and apply fungicide if infection is severe.",
    "Corn_(maize)___Northern_Leaf_Blight":
        "Apply fungicide early and practice crop rotation.",
    "Corn_(maize)___healthy":
        "No treatment required. Maintain soil nutrients.",

    # Grape
    "Grape___Black_rot":
        "Remove infected fruits and leaves. Apply fungicide and improve air circulation.",
    "Grape___Esca_(Black_Measles)":
        "Prune infected wood and disinfect tools. Remove severely infected vines.",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)":
        "Apply copper fungicide and improve drainage.",
    "Grape___healthy":
        "No treatment needed. Maintain proper pruning and spacing.",

    # Orange
    "Orange___Haunglongbing_(Citrus_greening)":
        "Remove infected trees immediately. Control psyllid insects and use disease-free seedlings.",

    # Peach
    "Peach___Bacterial_spot":
        "Apply copper spray and avoid overhead irrigation.",
    "Peach___healthy":
        "No treatment required. Maintain proper watering.",

    # Pepper
    "Pepper,_bell___Bacterial_spot":
        "Use copper-based spray and practice crop rotation.",
    "Pepper,_bell___healthy":
        "No treatment needed. Maintain soil fertility.",

    # Potato
    "Potato___Early_blight":
        "Apply fungicide and remove infected leaves. Practice crop rotation.",
    "Potato___Late_blight":
        "Remove infected plants immediately and apply fungicide.",
    "Potato___healthy":
        "No treatment required. Ensure proper irrigation.",

    # Raspberry
    "Raspberry___healthy":
        "No treatment required. Maintain proper plant spacing.",

    # Soybean
    "Soybean___healthy":
        "No treatment required. Maintain balanced fertilization.",

    # Squash
    "Squash___Powdery_mildew":
        "Apply sulfur-based fungicide or neem oil weekly. Remove infected leaves and improve air circulation.",

    # Strawberry
    "Strawberry___Leaf_scorch":
        "Remove infected leaves and apply fungicide. Improve air circulation.",
    "Strawberry___healthy":
        "No treatment required. Ensure proper drainage.",

    # Tomato
    "Tomato___Bacterial_spot":
        "Apply copper spray and remove infected plants.",
    "Tomato___Early_blight":
        "Remove infected leaves and apply fungicide.",
    "Tomato___Late_blight":
        "Remove infected plants immediately and apply fungicide.",
    "Tomato___Leaf_Mold":
        "Improve air circulation and reduce humidity. Apply fungicide if needed.",
    "Tomato___Septoria_leaf_spot":
        "Remove infected leaves and apply fungicide.",
    "Tomato___Spider_mites Two-spotted_spider_mite":
        "Spray neem oil or insecticidal soap. Increase humidity.",
    "Tomato___Target_Spot":
        "Remove infected leaves and apply fungicide.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":
        "Control whiteflies and remove infected plants.",
    "Tomato___Tomato_mosaic_virus":
        "Remove infected plants and disinfect tools.",
    "Tomato___healthy":
        "No treatment required. Maintain proper watering and fertilization."
}

# --------------------------
# UI Design
# --------------------------
st.markdown("<h1 style='text-align:center;color:#2e7d32;'>🌿 AgriSense</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align:center;'>AI Powered Plant Disease Detection</h4>", unsafe_allow_html=True)
st.write("---")

st.subheader("📤 Upload Leaf Image")

uploaded_file = st.file_uploader("Choose an image", type=["jpg","jpeg","png"])

if uploaded_file is not None:

    img = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.image(uploaded_file, width=400)


    # Preprocess
    img_resized = img.resize((128,128))
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    predicted_class = class_names[class_index]
    clean_name = clean_class_name(predicted_class)

    with col2:
        st.success("🩺 Prediction Result")
        st.markdown(f"### {clean_name}")
        st.progress(int(confidence))
        st.write(f"Confidence: {confidence:.2f}%")

        if predicted_class in treatment_dict:
            st.warning("🌱 Treatment Suggestion")
            st.write(treatment_dict[predicted_class])
        else:
            st.info("No treatment suggestion available.")

st.write("---")
st.caption("AgriSense | Streamlit + TensorFlow")
