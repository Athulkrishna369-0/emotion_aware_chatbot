import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from chatbot_logic import chatbot_response

st.set_page_config(page_title="Emotion-Aware Chatbot", layout="centered")
st.title("🧠 Emotion-Aware Chatbot")

@st.cache_resource
def load_model():
    model = BertForSequenceClassification.from_pretrained("saved_model")
    tokenizer = BertTokenizer.from_pretrained("saved_model")
    model.eval()
    return model, tokenizer

model, tokenizer = load_model()

label_map = {
    0: "Sadness 😔",
    1: "Joy 😊",
    2: "Love ❤️",
    3: "Anger 😡",
    4: "Fear 😨",
    5: "Surprise 😲"
}

user_text = st.text_area("💬 Type your message:")

if st.button("Send"):
    if user_text.strip() == "":
        st.warning("Please enter a message.")
    else:
        encoded = tokenizer(
            user_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=64
        )

        with torch.no_grad():
            output = model(**encoded)

        probs = torch.softmax(output.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()

        emotion = label_map[pred]
        reply = chatbot_response(emotion)

        st.markdown(f"### 🧠 Detected Emotion: {emotion}")
        st.progress(float(probs[0][pred]))

        st.markdown("### 🤖 Chatbot Response")
        st.info(reply)
