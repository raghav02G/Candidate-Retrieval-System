import os
import streamlit as st
from pydantic import SecretStr
from retrieval.cv_matcher import CVMatcher
from langchain_groq import ChatGroq
from models.candidate_profile import JobInfo

def to_job_info(obj) -> JobInfo:
    if isinstance(obj, JobInfo):
        return obj
    elif isinstance(obj, dict):
        return JobInfo.model_validate(obj)
    else:
        raise ValueError(f"Unexpected type: {type(obj)}")
    
st.title("Dynamic Candidate Finder with LLM")

# Input API Key
groq_api_key = st.text_input(
    "Enter your GROQ API Key",
    type="password",
    value=os.getenv("GROQ_API_KEY") or ""
)
if not groq_api_key:
    st.warning("Please provide a GROQ API Key to continue.")
    st.stop()

# Input Job Description
job_description_text = st.text_area(
    "Enter the Job Description",
    "Looking for a Python backend engineer with FastAPI experience, Docker, and PostgreSQL."
)

# Optional: Upload new CVs to add to vector DB
uploaded_files = st.file_uploader(
    "Optionally upload CVs to add to the database",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

# Button to trigger processing
if st.button("Find Top Candidates"):
    matcher = CVMatcher(groq_api_key)

    # Step 1: Process uploaded CVs if any
    if uploaded_files:
        st.info("Processing uploaded CVs...")
        for file in uploaded_files:
            file_path = f"temp_{file.name}"
            with open(file_path, "wb") as f:
                f.write(file.getbuffer())
            matcher.process_cv(file_path)
            st.success(f"Processed {file.name}")

    # Step 2: Generate structured job info using LLM
    llm = ChatGroq(
        api_key=SecretStr(groq_api_key),
        model="moonshotai/kimi-k2-instruct-0905",
        temperature=0.2
    )
    structured_llm = llm.with_structured_output(JobInfo)
    prompt = f"""
    You are given the following job description:

    {job_description_text}

    Based on this description, generate a Python backend job profile. 
    Include the following fields in JSON format strictly matching the JobInfo model:

    - job_description: a concise, clear version of the given description
    - required_skills: list of mandatory skills
    - preferred_skills: list of nice-to-have skills
    - min_experience: minimum years of relevant experience
    - preferred_experience: ideal years of experience

    Return a JSON object matching exactly the JobInfo model:

    {{
        "job_description": "...",
        "required_skills": ["..."],
        "preferred_skills": ["..."],
        "min_experience": ...,
        "preferred_experience": ...
    }}

    Do NOT include explanations, markdown, or extra text. Only JSON.

    """

    messages = [  
        ("system", "You are a helpful assitant whose task to is to understand given job decription and extract text in a structured manner"),
        ("human", prompt),  
    ]

    

    # job_info_raw = structured_llm.invoke(messages)

    # print("JOBB INFOO")
    # st.text(f"JOBBBB\n {job_info_raw}",)
    # st.text(type(job_info_raw))
    # job_info = to_job_info(job_info_raw)

    # Step 3: Search for candidates in vector DB
    best_candidates = matcher.find_best_candidates(
        job_description="We are looking for a highly skilled Python backend engineer to join our team. The ideal candidate will have strong experience in building scalable APIs using FastAPI and integrating with relational databases such as PostgreSQL. Experience with Docker and containerized deployments is preferred. The role requires collaboration with frontend engineers and DevOps teams to deliver robust, high-performance applications. Candidates should have a minimum of 2 years of backend development experience, with 5 years preferred. Excellent problem-solving skills and familiarity with agile development processes are a plus",
        required_skills= ["Python", "FastAPI", "PostgreSQL", "Backend Development"],
        preferred_skills=["Docker", "Containerized Deployments", "DevOps Collaboration", "Agile Development", "Problem Solving"],
        min_experience=2,
        preferred_experience=5,
        top_k=10
    )

    # Step 4: Display results
    if best_candidates:
        st.subheader("Top Candidates")
        for idx, candidate in enumerate(best_candidates, start=1):
            st.markdown(f"### Candidate {idx}")
            for key, value in candidate.items():
                st.markdown(f"**{key}:** {value}")
    else:
        st.info("No candidates found in the database matching the job description.")
