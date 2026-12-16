import streamlit as st
import numpy as np
import json
from PIL import Image
from tensorflow import keras

st.set_page_config(page_title="Crop Disease Detector", page_icon="🌾")
st.title("🌾 Crop Disease Detector")
st.write("Upload a clear photo of a single leaf.")

@st.cache_resource
def load():
    m = keras.models.load_model("best_model.keras")
    c = json.load(open("classes.json"))
    return m, c

model, classes = load()

TIPS = {
    "healthy": "Plant looks healthy. Keep monitoring.",
    "blight": "Remove infected leaves. Use a suitable fungicide. Avoid overhead watering.",
    "rust": "Remove infected leaves. Apply fungicide. Improve air flow.",
    "spot": "Remove affected leaves. Avoid wetting leaves. Use copper-based spray.",
    "mildew": "Improve air flow. Apply sulfur or neem-based spray.",
    "virus": "No cure. Remove infected plants. Control insects like whiteflies.",
    "scab": "Remove fallen leaves. Apply fungicide early in the season.",
    "rot": "Prune infected parts. Apply fungicide. Keep area clean.",
}

def tip(name):
    n = name.lower()
    for k, v in TIPS.items():
        if k in n:
            return v
    return "Consult a local agriculture expert."

file = st.file_uploader("Upload leaf photo", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, use_container_width=True)
    x = np.expand_dims(np.array(img.resize((224, 224)), dtype="float32"), 0)
    p = model.predict(x)[0]
    i = int(np.argmax(p))
    name = classes[i].replace("___", " - ").replace("_", " ")
    st.subheader(name)
    st.write(f"Confidence: {p[i]*100:.1f}%")
    if p[i] < 0.6:
        st.warning("Low confidence. Try a clearer photo.")
    st.info(tip(classes[i]))
