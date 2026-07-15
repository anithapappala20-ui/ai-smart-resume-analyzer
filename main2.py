import streamlit as st
import os
import re
import cv2
import numpy as np
from dotenv import load_dotenv
from pdfminer.high_level import extract_text
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq
from PIL import Image
import pytesseract

# ================= ENV SETUP =================
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("❌ GROQ_API_KEY not found. Please check your .env file.")
    st.stop()

# Optional (Windows users – uncomment if needed)
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ================= STREAMLIT CONFIG =================
st.set_page_config(page_title="AI Resume Analyzer", layout="wide")
st.title("📄 AI Resume Analyzer")

# ================= SESSION STATES =================
if "form_submitted" not in st.session_state:
    st.session_state.form_submitted = False

if "resume" not in st.session_state:
    st.session_state.resume = ""

if "job_desc" not in st.session_state:
    st.session_state.job_desc = ""

# ================= RESUME EXTRACTION =================
def extract_pdf_text(file):
    try:
        return extract_text(file)
    except:
        return ""

def extract_image_text(file):
    image = Image.open(file).convert("RGB")
    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return pytesseract.image_to_string(gray)

def extract_text_file(file):
    return file.read().decode("utf-8")

def extract_resume(file):
    if file.type == "application/pdf":
        return extract_pdf_text(file)
    elif file.type in ["image/png", "image/jpeg"]:
        return extract_image_text(file)
    elif file.type == "text/plain":
        return extract_text_file(file)
    else:
        return ""

# ================= ATS SCORE =================
def calculate_similarity(text1, text2):
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    emb1 = model.encode([text1])
    emb2 = model.encode([text2])
    return cosine_similarity(emb1, emb2)[0][0]

# ================= GROQ REPORT =================
def get_report(resume, job_desc):
    client = Groq(api_key=api_key)

    prompt = f"""
You are an AI Resume Analyzer.

Analyze the candidate resume against the job description.

Instructions:
- Extract evaluation points from the job description
- Score each point out of 5
- Use:
  ✅ if matched
  ❌ if not matched
  ⚠️ if unclear
- Explain each score
- End with heading: "Suggestions to improve your resume:"

Candidate Resume:
{resume}

Job Description:
{job_desc}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

# ================= SCORE EXTRACTION =================
def extract_scores(text):
    scores = re.findall(r'(\d+(?:\.\d+)?)/5', text)
    return [float(s) for s in scores]

# ================= FORM =================
if not st.session_state.form_submitted:
    with st.form("resume_form"):
        resume_file = st.file_uploader(
            "Upload Resume (PDF / Image / TXT)",
            type=["pdf", "png", "jpg", "jpeg", "txt"]
        )

        manual_resume = st.text_area(
            "Or paste resume text (optional)",
            placeholder="Paste resume content here..."
        )

        st.session_state.job_desc = st.text_area(
            "Enter Job Description",
            placeholder="Paste job description here..."
        )

        submit = st.form_submit_button("Analyze Resume")

        if submit:
            if manual_resume.strip():
                st.session_state.resume = manual_resume
            elif resume_file:
                st.session_state.resume = extract_resume(resume_file)
            else:
                st.warning("Please upload a resume or paste resume text.")
                st.stop()

            if not st.session_state.job_desc.strip():
                st.warning("Please provide job description.")
                st.stop()

            st.session_state.form_submitted = True
            st.rerun()

# ================= RESULTS =================
if st.session_state.form_submitted:
    st.info("🔍 Analyzing resume...")

    ats_score = calculate_similarity(
        st.session_state.resume,
        st.session_state.job_desc
    )

    col1, col2 = st.columns(2, border=True)

    with col1:
        st.subheader("📊 ATS Similarity Score")
        st.metric("Similarity", round(ats_score, 3))

    report = get_report(
        st.session_state.resume,
        st.session_state.job_desc
    )

    scores = extract_scores(report)
    avg_score = round(sum(scores) / (5 * len(scores)), 3) if scores else 0

    with col2:
        st.subheader("🤖 AI Evaluation Score")
        st.metric("Average Score", avg_score)

    st.success("✅ Analysis completed")

    st.subheader("📄 AI Resume Analysis Report")
    st.markdown(
        f"<div style='background-color:#111;padding:15px;border-radius:10px'>{report}</div>",
        unsafe_allow_html=True
    )

    st.download_button(
        "⬇️ Download Report",
        report,
        file_name="AI_Resume_Report.txt"
    )

    if st.button("🔁 Analyze Another Resume"):
        st.session_state.form_submitted = False
        st.rerun()
