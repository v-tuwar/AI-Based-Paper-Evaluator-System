import streamlit as st
from ocr import extract_text
from bert_scorer import predict_score

st.title("📝 AI Answer Evaluation System")

model = st.text_area("Model Answer")
uploaded_file = st.file_uploader("Upload Image", type=["png","jpg","jpeg"])

student_text = ""

if uploaded_file:
    student_text = extract_text(uploaded_file)
    st.write("Extracted:", student_text)

if st.button("Evaluate"):
    if model and student_text:
        score = predict_score(model, student_text)
        st.write("Score:", score)