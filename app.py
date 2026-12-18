
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import numpy as np

st.set_page_config(
    page_title="Weed Detection Using YOLO",
    page_icon="🌱",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #071d16;
    color: white;
}
h1, h2, h3 {
    color: #8eea83 !important;
}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = Path(__file__).parent / "best.pt"

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

st.title("🌱 WEED DETECTION USING YOLO")
st.subheader("AI-Powered Agricultural Weed Identification")
st.write("Upload an agricultural field image to identify weeds.")

if not MODEL_PATH.exists():
    st.error("Trained model best.pt not found.")
    st.stop()

model = load_model()

uploaded = st.file_uploader(
    "Upload Field Image",
    type=["jpg", "jpeg", "png"]
)

confidence = st.slider(
    "Detection Confidence",
    0.10, 0.90, 0.25, 0.05
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")

    if st.button("🌿 Detect Weeds"):
        with st.spinner("Detecting weeds..."):
            result = model.predict(
                np.array(image),
                conf=confidence,
                verbose=False
            )[0]

        annotated = result.plot()[:, :, ::-1]

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Uploaded Image",
                     use_container_width=True)

        with col2:
            st.image(annotated, caption="Detection Result",
                     use_container_width=True)

        st.markdown("## 📊 Detection Details")
        st.metric("Total Weed Detections", len(result.boxes))

        if len(result.boxes):
            for box in result.boxes:
                name = model.names[int(box.cls[0])]
                score = float(box.conf[0]) * 100
                st.success(f"{name}: {score:.2f}%")
        else:
            st.info("No weeds detected.")

st.markdown("---")
st.markdown("""
**Project:** Weed Detection Using YOLOv8n

**Student:** Dhanya Shree K

**USN:** 4PS24CI014

**Department:** Artificial Intelligence and Machine Learning

**Academic Year:** 2026–2027
""")
