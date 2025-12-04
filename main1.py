import streamlit as st                      # For building interactive web apps
from pdfminer.high_level import extract_text # To extract text content from PDF resumes
from sentence_transformers import SentenceTransformer # For generating embeddings using BERT-like models
from sklearn.metrics.pairwise import cosine_similarity # For calculating similarity between resume and JD embeddings
from groq import Groq                       # To access Groq API for LLM-based resume analysis
import re                                   # For regular expressions (used in score extraction)
from dotenv import load_dotenv              # For loading environment variables from .env file
import os                                   # For accessing environment variables

# ================== ENVIRONMENT SETUP ==================
# Load environment variables from .env file
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")  # Fetch the Groq API key securely from environment

# ================== SESSION STATE INITIALIZATION ==================
# Used to preserve user data and app state between Streamlit reruns

if "form_submitted" not in st.session_state:
    st.session_state.form_submitted = False  # Tracks if the form was submitted

if "resumes" not in st.session_state:
    st.session_state.resumes = []            # Stores extracted resume texts

if "job_desc" not in st.session_state:
    st.session_state.job_desc = ""           # Stores job description text

# ================== APP TITLE ==================
st.title("AI Resume Analyzer (Multi-Resume Version)")

# ================== FUNCTION DEFINITIONS ==================

def extract_pdf_text(uploaded_file):
    """
    Extracts text from a given PDF file using pdfminer.
    Handles exceptions gracefully and returns extracted text.
    """
    try:
        extracted_text = extract_text(uploaded_file)
        return extracted_text
    except Exception as e:
        st.error(f"Error extracting text from PDF: {str(e)}")
        return "Could not extract text from the PDF file."

def calculate_similarity_bert(text1, text2):
    """
    Calculates ATS (Applicant Tracking System) similarity between
    resume text and job description using a SentenceTransformer model.
    Returns cosine similarity score between embeddings.
    """
    ats_model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
    embeddings1 = ats_model.encode([text1])
    embeddings2 = ats_model.encode([text2])
    similarity = cosine_similarity(embeddings1, embeddings2)[0][0]
    return similarity

def get_report(resume, job_desc):
    """
    Sends the resume and job description to Groq LLM for detailed analysis.
    The LLM compares resume with JD, rates alignment, and provides improvement tips.
    """
    client = Groq(api_key=api_key)
    prompt = f"""
    # Context:
    - You are an AI Resume Analyzer, you will be given Candidate's resume and Job Description.

    # Instruction:
    - Analyze candidate's resume based on the job description points.
    - Give a detailed explanation with a score (out of 5) for each point.
    - ✅ if aligned, ❌ if not, ⚠ if unsure.
    - End with "Suggestions to improve your resume:" and give actionable advice.

    # Inputs:
    Candidate Resume: {resume}
    ---
    Job Description: {job_desc}

    # Output:
    - Each point should start with the score (e.g. 3/5 ✅).
    """
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="llama-3.3-70b-versatile",
    )
    return chat_completion.choices[0].message.content

def extract_scores(text):
    """
    Uses regex to find all numeric scores (e.g. 3/5, 4.5/5) in the AI-generated report.
    Returns a list of float values for calculating average scores.
    """
    pattern = r'(\d+(?:\.\d+)?)/5'
    matches = re.findall(pattern, text)
    scores = [float(match) for match in matches]
    return scores

# ================== MAIN APP WORKFLOW ==================

# --------- FORM SECTION (Before Submission) ---------
if not st.session_state.form_submitted:
    with st.form("my_form"):
        # Allow users to upload multiple PDF resumes
        resume_files = st.file_uploader(
            "Upload one or more Resumes/CVs in PDF format",
            type="pdf",
            accept_multiple_files=True
        )

        # Input field for Job Description
        st.session_state.job_desc = st.text_area(
            "Enter the Job Description of the role:",
            placeholder="Job Description..."
        )

        # Submit button
        submitted = st.form_submit_button("Analyze")

        # Process on submission
        if submitted:
            if st.session_state.job_desc and resume_files:
                st.info("Extracting information from resumes...")
                # Extract text for each uploaded PDF and store in session
                st.session_state.resumes = [extract_pdf_text(file) for file in resume_files]
                st.session_state.form_submitted = True
                st.rerun()  # Refresh app to move to analysis phase
            else:
                st.warning("Please upload at least one resume and enter a job description.")

# --------- ANALYSIS SECTION (After Submission) ---------
if st.session_state.form_submitted:
    # Loop through all uploaded resumes
    for i, resume_text in enumerate(st.session_state.resumes, start=1):
        st.markdown(f"### 📄 Resume {i} Analysis")

        # Temporary status message
        score_place = st.info("Generating scores...")

        # Compute ATS similarity using BERT embeddings
        ats_score = calculate_similarity_bert(resume_text, st.session_state.job_desc)

        # Two-column layout for displaying scores
        col1, col2 = st.columns(2, border=True)
        with col1:
            st.write("ATS Similarity Score:")
            st.subheader(str(round(ats_score, 3)))

        # Get detailed AI evaluation report using LLM
        report = get_report(resume_text, st.session_state.job_desc)

        # Extract individual scores and compute average normalized to 5
        report_scores = extract_scores(report)
        if report_scores:
            avg_score = sum(report_scores) / (5 * len(report_scores))
        else:
            avg_score = 0.0

        with col2:
            st.write("AI Evaluation Average Score:")
            st.subheader(str(round(avg_score, 3)))

        score_place.success("Scores generated successfully!")

        # Display the AI-generated report with styling
        st.subheader("AI Generated Analysis Report:")
        st.markdown(f"""
        <div style='text-align: left; background-color: #000000; color: white; padding: 10px; border-radius: 10px; margin: 10px 0;'>
            {report}
        </div>
        """, unsafe_allow_html=True)

        # Provide download button for each resume's report
        st.download_button(
            label=f"Download Report for Resume {i}",
            data=report,
            file_name=f"report_resume_{i}.txt",
            icon=":material/download:",
        )

        # Divider for visual separation between resumes
        st.divider()