import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


# =========================
# 1. Model
# =========================

MODEL_NAME = "google/vit-base-patch16-224"


# =========================
# 2. Load Model
# =========================

@st.cache_resource
def load_model():

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME
    )

    return processor, model


processor, model = load_model()


# =========================
# 3. Prediction Function
# =========================

def predict_image(image):

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]

    top_probs, top_indices = torch.topk(
        probabilities,
        5
    )

    predictions = []

    for prob, index in zip(top_probs, top_indices):

        label = model.config.id2label[index.item()]
        confidence = float(prob) * 100

        predictions.append(
            (label, confidence)
        )

    return predictions


# =========================
# 4. Streamlit UI
# =========================

st.title("🖼️ Image Classification")

st.write(
    "Upload an image and the pretrained ViT model "
    "will predict what is in the image."
)


uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)


# =========================
# 5. Prediction
# =========================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Classify Image"):

        predictions = predict_image(image)

        st.subheader("Top 5 Predictions")

        for label, confidence in predictions:

            st.write(
                f"**{label}** — {confidence:.2f}%"
            )
