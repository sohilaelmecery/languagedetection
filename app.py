import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification



MODEL_NAME = "papluca/xlm-roberta-base-language-detection"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    return tokenizer, model

tokenizer, model = load_model()


labels = model.config.id2label

language_names = {
    "ja": "Japanese",
    "nl": "Dutch",
    "ar": "Arabic",
    "pl": "Polish",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "tr": "Turkish",
    "es": "Spanish",
    "hi": "Hindi",
    "el": "Greek",
    "ur": "Urdu",
    "bg": "Bulgarian",
    "en": "English",
    "fr": "French",
    "zh": "Chinese",
    "ru": "Russian",
    "th": "Thai",
    "sw": "Swahili",
    "vi": "Vietnamese"
}



def predict_language(text):

    if len(text.strip()) == 0:
        return "Please enter some text.", 0.0

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)[0]

    predicted_id = torch.argmax(probs).item()

    language_code = labels[predicted_id]
    predicted_language = language_names[language_code]

    confidence = float(probs[predicted_id]) * 100

    return predicted_language, confidence



st.title("🌍 Language Detection")
st.write(
    "Enter a text and the pretrained model will detect its language."
)

text = st.text_area(
    "Enter your text:",
    placeholder="Type your text here..."
)

if st.button("Detect Language"):

    language, confidence = predict_language(text)

    st.success(f"Detected Language: {language}")
    st.info(f"Confidence: {confidence:.2f}%")
