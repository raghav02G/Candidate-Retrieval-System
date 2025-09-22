import os
import json
import uuid
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import logging

# Core dependencies
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    Range,
    MatchValue,
    MatchAny,
)
from sentence_transformers import SentenceTransformer
import PyPDF2
from docx import Document
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Pydantic models for structured outputs
class CompanyInfo(BaseModel):
    """Company information structure"""

    name: str = Field(description="Company name")
    tenure: int = Field(description="Years worked at the company")
    role: str = Field(description="Job title/role at the company")


class CandidateData(BaseModel):
    """Structured candidate information extracted from CV"""

    name: str = Field(description="Full name of the candidate")
    skills: List[str] = Field(
        description="List of technical skills, normalized (e.g., 'React.js' -> 'React')"
    )
    projects: List[str] = Field(
        description="List of project descriptions, brief but informative"
    )
    years_experience: int = Field(description="Total years of professional experience")
    companies: List[CompanyInfo] = Field(
        description="List of companies worked at with tenure and role"
    )
    certifications: List[str] = Field(description="List of professional certifications")
    education: str = Field(description="Highest education degree")
    location: str = Field(description="Current location (City, Country)")
    email: str = Field(description="Email address")
    phone: str = Field(description="Phone number")
    summary: str = Field(
        description="Professional summary combining skills and key experiences in 2-3 sentences"
    )


class CandidateRanking(BaseModel):
    """LLM-based candidate ranking structure"""

    ranked_candidate_indices: List[int] = Field(
        description="List of candidate indices ranked from best to worst match (1-based indexing)"
    )
    reasoning: str = Field(description="Brief explanation of the ranking rationale")


@dataclass
class CandidateProfile:
    """Structure for candidate information extracted from CV"""

    candidate_id: str
    name: str
    skills: List[str]
    projects: List[str]
    years_experience: int
    companies: List[
        Dict[str, Any]
    ]  # [{"name": "Company", "tenure": 2, "role": "Engineer"}]
    certifications: List[str]
    education: str
    location: str
    email: str
    phone: str
    summary: str


@dataclass
class JobRequirements:
    """Structure for job requirements"""

    title: str
    required_skills: List[str]
    preferred_skills: List[str]
    min_experience: int
    preferred_experience: int
    location: Optional[str] = None
    education_level: Optional[str] = None


class CVParser:
    """LangChain Groq-based CV parser for structured data extraction"""

    def __init__(self, groq_api_key: str, model_name: str = "mixtral-8x7b-32768"):
        self.llm = ChatGroq(
            groq_api_key=groq_api_key, model_name=model_name, temperature=0.1
        )
        self.structured_llm = self.llm.with_structured_output(CandidateData)

    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        try:
            with open(file_path, "rb") as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            logger.error(f"Error extracting PDF text: {e}")
            return ""

    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            logger.error(f"Error extracting DOCX text: {e}")
            return ""

    def parse_cv(self, cv_text: str) -> CandidateProfile:
        """Parse CV text using LangChain Groq with structured output"""

        system_prompt = """You are an expert CV parser. Extract structured information from the CV text provided.

Guidelines for extraction:
- Normalize skills (e.g., "React.js" -> "React", "ML" -> "Machine Learning")
- Calculate total experience from all positions mentioned
- Keep project descriptions concise but informative (1-2 sentences each)
- If information is not available, use appropriate default values
- Ensure all extracted data is accurate and relevant
- For companies, calculate tenure in years (round to nearest year)
"""

        human_prompt = f"""Parse the following CV/Resume and extract structured information:

CV Text:
{cv_text}

Extract all relevant information according to the structured format."""

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ]

            response = self.structured_llm.invoke(messages)

            # Convert companies from Pydantic models to dicts
            companies_dict = [
                {"name": comp.name, "tenure": comp.tenure, "role": comp.role}
                for comp in response.companies
            ]

            # Create CandidateProfile with generated ID
            return CandidateProfile(
                candidate_id=str(uuid.uuid4()),
                name=response.name,
                skills=response.skills,
                projects=response.projects,
                years_experience=response.years_experience,
                companies=companies_dict,
                certifications=response.certifications,
                education=response.education,
                location=response.location,
                email=response.email,
                phone=response.phone,
                summary=response.summary,
            )

        except Exception as e:
            logger.error(f"Error parsing CV with LangChain Groq: {e}")
            # Return empty profile with generated ID
            return CandidateProfile(
                candidate_id=str(uuid.uuid4()),
                name="",
                skills=[],
                projects=[],
                years_experience=0,
                companies=[],
                certifications=[],
                education="",
                location="",
                email="",
                phone="",
                summary="",
            )


class QdrantVectorStore:
    """Qdrant vector database manager for CV storage and retrieval"""

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "cv_candidates",
    ):
        self.client = QdrantClient(url=qdrant_url)
        self.collection_name = collection_name
        self.embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.embedding_dimension = 384
        self._create_collection()

    def _create_collection(self):
        """Create Qdrant collection if it doesn't exist"""
        try:
            collections = self.client.get_collections().collections
            collection_names = [col.name for col in collections]

            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embedding_dimension, distance=Distance.COSINE
                    ),
                )
                logger.info(f"Created collection: {self.collection_name}")
            else:
                logger.info(f"Collection {self.collection_name} already exists")

        except Exception as e:
            logger.error(f"Error creating collection: {e}")

    def _create_searchable_content(self, profile: CandidateProfile) -> str:
        """Create combined content for vector embedding (Skills + Projects + Summary)"""
        skills_text = f"Skills: {', '.join(profile.skills)}"
        projects_text = f"Projects: {'. '.join(profile.projects)}"
        summary_text = f"Summary: {profile.summary}"

        return f"{skills_text}. {projects_text}. {summary_text}"

    def add_candidate(self, profile: CandidateProfile) -> bool:
        """Add candidate profile to vector database"""
        try:
            # Create searchable content and embedding
            searchable_content = self._create_searchable_content(profile)
            embedding = self.embedding_model.encode(searchable_content).tolist()

            # Prepare payload with metadata
            payload = {
                "candidate_id": profile.candidate_id,
                "name": profile.name,
                "skills": profile.skills,
                "projects": profile.projects,
                "years_experience": profile.years_experience,
                "companies": profile.companies,
                "certifications": profile.certifications,
                "education": profile.education,
                "location": profile.location,
                "email": profile.email,
                "phone": profile.phone,
                "summary": profile.summary,
                "content": searchable_content,
                "created_at": datetime.now().isoformat(),
            }

            # Insert into Qdrant
            point = PointStruct(
                id=profile.candidate_id, vector=embedding, payload=payload
            )

            self.client.upsert(collection_name=self.collection_name, points=[point])

            logger.info(f"Added candidate: {profile.name} ({profile.candidate_id})")
            return True

        except Exception as e:
            logger.error(f"Error adding candidate: {e}")
            return False

    def search_candidates(
        self, job_requirements: JobRequirements, top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """Search for candidates matching job requirements"""
        try:
            # Create search query from job requirements
            search_query = f"""
            Required skills: {", ".join(job_requirements.required_skills)}
            Preferred skills: {", ".join(job_requirements.preferred_skills)}
            Job title: {job_requirements.title}
            """

            # Generate embedding for search
            query_embedding = self.embedding_model.encode(search_query).tolist()

            # Create filters for metadata
            filters = []

            # Experience filter
            if job_requirements.min_experience > 0:
                filters.append(
                    FieldCondition(
                        key="years_experience",
                        range=Range(gte=job_requirements.min_experience),
                    )
                )

            # Location filter (if specified)
            if job_requirements.location:
                filters.append(
                    FieldCondition(
                        key="location",
                        match=MatchValue(value=job_requirements.location),
                    )
                )

            # Skills filter (at least one required skill should match)
            if job_requirements.required_skills:
                filters.append(
                    FieldCondition(
                        key="skills",
                        match=MatchAny(any=job_requirements.required_skills),
                    )
                )

            # Build filter object
            filter_obj = Filter(must=filters) if filters else None

            # Perform vector search
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                query_filter=filter_obj,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )

            # Process results
            candidates = []
            for result in search_results:
                candidate_data = result.payload
                candidate_data["similarity_score"] = result.score
                candidates.append(candidate_data)

            logger.info(f"Found {len(candidates)} matching candidates")
            return candidates

        except Exception as e:
            logger.error(f"Error searching candidates: {e}")
            return []


class CVMatcher:
    """Main CV matching system with LangChain Groq LLM reranking"""

    def __init__(
        self,
        groq_api_key: str,
        qdrant_url: str = "http://localhost:6333",
        model_name: str = "moonshotai/kimi-k2-instruct-0905",
    ):
        self.parser = CVParser(groq_api_key, model_name)
        self.vector_store = QdrantVectorStore(qdrant_url)
        self.llm = ChatGroq(
            groq_api_key=groq_api_key, model_name=model_name, temperature=0.1
        )
        self.ranking_llm = self.llm.with_structured_output(CandidateRanking)

    def process_cv(self, file_path: str) -> bool:
        """Process and store a CV file"""
        try:
            # Extract text based on file type
            if file_path.lower().endswith(".pdf"):
                cv_text = self.parser.extract_text_from_pdf(file_path)
            elif file_path.lower().endswith(".docx"):
                cv_text = self.parser.extract_text_from_docx(file_path)
            else:
                with open(file_path, "r", encoding="utf-8") as f:
                    cv_text = f.read()

            if not cv_text.strip():
                logger.error("No text extracted from CV")
                return False

            # Parse CV using LLM
            profile = self.parser.parse_cv(cv_text)

            if not profile.name:
                logger.error("Failed to extract candidate information")
                return False

            # Store in vector database
            return self.vector_store.add_candidate(profile)

        except Exception as e:
            logger.error(f"Error processing CV: {e}")
            return False

    def _calculate_experience_score(
        self, candidate_exp: int, min_req: int, preferred_req: int
    ) -> float:
        """Calculate experience match score"""
        if candidate_exp >= preferred_req:
            return 1.0
        elif candidate_exp >= min_req:
            return 0.5 + 0.5 * (candidate_exp - min_req) / max(
                1, preferred_req - min_req
            )
        else:
            return 0.3 * (candidate_exp / max(1, min_req))

    def _calculate_skills_score(
        self,
        candidate_skills: List[str],
        required_skills: List[str],
        preferred_skills: List[str],
    ) -> float:
        """Calculate skills match score"""
        candidate_skills_lower = [skill.lower() for skill in candidate_skills]

        # Required skills match
        required_matches = sum(
            1 for skill in required_skills if skill.lower() in candidate_skills_lower
        )
        required_score = required_matches / max(1, len(required_skills))

        # Preferred skills match
        preferred_matches = sum(
            1 for skill in preferred_skills if skill.lower() in candidate_skills_lower
        )
        preferred_score = (
            preferred_matches / max(1, len(preferred_skills)) if preferred_skills else 0
        )

        return 0.7 * required_score + 0.3 * preferred_score

    def rerank_with_llm(
        self, candidates: List[Dict[str, Any]], job_description: str, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Rerank candidates using LangChain Groq with structured output"""
        if not candidates:
            return []

        try:
            # Prepare candidate summaries for LLM (limit to top 15 for processing)
            candidate_summaries = []
            for i, candidate in enumerate(candidates[:15]):
                # Get company names safely
                company_names = []
                if candidate.get("companies"):
                    for comp in candidate["companies"][:3]:
                        if isinstance(comp, dict) and "name" in comp:
                            company_names.append(comp["name"])
                        elif isinstance(comp, str):
                            company_names.append(comp)

                summary = f"""
Candidate {i + 1}: {candidate.get("name", "Unknown")}
Experience: {candidate.get("years_experience", 0)} years
Skills: {", ".join(candidate.get("skills", [])[:10])}
Summary: {candidate.get("summary", "No summary available")}
Companies: {", ".join(company_names)}
Projects: {". ".join(candidate.get("projects", [])[:2])}
"""
                candidate_summaries.append(summary.strip())

            system_prompt = """You are an expert recruiter with years of experience in matching candidates to job requirements. 

Your task is to rank candidates from best to worst match for a given job description.

Consider these factors in your ranking:
1. Skills alignment with job requirements (most important)
2. Relevant experience and years in the field
3. Quality of past projects and companies worked at
4. Overall profile fit for the role
5. Career progression and growth trajectory

Provide your ranking as a list of candidate numbers (1-based indexing) from best to worst match."""

            human_prompt = f"""Job Description:
{job_description}

Candidates to rank:
{chr(10).join(candidate_summaries)}

Rank these candidates from best to worst match for this job. Return the ranking with reasoning."""

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ]

            response = self.ranking_llm.invoke(messages)

            # Reorder candidates based on LLM ranking
            reranked_candidates = []
            for rank_position, candidate_idx in enumerate(
                response.ranked_candidate_indices[:top_k]
            ):
                if 1 <= candidate_idx <= len(candidates):
                    candidate = candidates[candidate_idx - 1].copy()
                    candidate["llm_rank"] = rank_position + 1
                    candidate["llm_reasoning"] = response.reasoning
                    reranked_candidates.append(candidate)

            logger.info(f"LLM reranked {len(reranked_candidates)} candidates")
            return reranked_candidates

        except Exception as e:
            logger.error(f"Error in LangChain Groq reranking: {e}")
            # Fallback to original order
            fallback_candidates = candidates[:top_k]
            for i, candidate in enumerate(fallback_candidates):
                candidate["llm_rank"] = i + 1
                candidate["llm_reasoning"] = "Fallback ranking due to LLM error"
            return fallback_candidates

    def find_best_candidates(
        self,
        job_description: str,
        required_skills: List[str],
        preferred_skills: List[str]|None = None,
        min_experience: int = 0,
        preferred_experience: int = 5,
        location: str|None = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Find and rank best candidates for a job"""

        if preferred_skills is None:
            preferred_skills = []

        # Create job requirements
        job_req = JobRequirements(
            title="Software Engineer",  # Could be extracted from job_description
            required_skills=required_skills,
            preferred_skills=preferred_skills,
            min_experience=min_experience,
            preferred_experience=preferred_experience,
            location=location,
        )

        # Stage 1: Vector search with metadata filtering
        candidates = self.vector_store.search_candidates(job_req, top_k=20)

        if not candidates:
            logger.info("No candidates found matching criteria")
            return []

        # Stage 2: Calculate additional scores
        for candidate in candidates:
            # Experience score
            exp_score = self._calculate_experience_score(
                candidate["years_experience"], min_experience, preferred_experience
            )

            # Skills score
            skills_score = self._calculate_skills_score(
                candidate["skills"], required_skills, preferred_skills
            )

            # Combined score
            candidate["experience_score"] = exp_score
            candidate["skills_score"] = skills_score
            candidate["combined_score"] = (
                0.4 * candidate["similarity_score"]
                + 0.3 * skills_score
                + 0.3 * exp_score
            )

        # Sort by combined score
        candidates.sort(key=lambda x: x["combined_score"], reverse=True)

        # Stage 3: LLM reranking
        final_candidates = self.rerank_with_llm(candidates, job_description, top_k)

        return final_candidates


# Example usage and testing
if __name__ == "__main__":
    # Initialize the system
    GROQ_API_KEY = ""  # Replace with actual key
    QDRANT_URL = "http://localhost:6333"
    MODEL_NAME = "moonshotai/kimi-k2-instruct-0905"  # Can also use "llama2-70b-4096", "gemma-7b-it"

    matcher = CVMatcher(GROQ_API_KEY, QDRANT_URL, MODEL_NAME)

    # Example: Process a CV file
    # success = matcher.process_cv("path/to/cv.pdf")
    # print(f"CV processing successful: {success}")

    # Example: Find best candidates
    job_desc = """
    We are looking for a Senior Python Developer with 3+ years experience.
    Must have experience with Django, REST APIs, and PostgreSQL.
    AWS experience preferred. Remote work available.
    """

    best_candidates = matcher.find_best_candidates(
        job_description=job_desc,
        required_skills=["Python", "Django", "REST API", "PostgreSQL"],
        preferred_skills=["AWS", "Docker", "Redis"],
        min_experience=3,
        preferred_experience=5,
        top_k=5,
    )

    print(f"Found {len(best_candidates)} best candidates:")
    for i, candidate in enumerate(best_candidates, 1):
        print(f"\n{i}. {candidate['name']}")
        print(f"   Experience: {candidate['years_experience']} years")
        print(f"   Skills: {', '.join(candidate['skills'][:5])}")
        print(f"   Score: {candidate.get('combined_score', 0):.3f}")
        print(f"   LLM Rank: {candidate.get('llm_rank', 'N/A')}")
        if candidate.get("llm_reasoning"):
            print(f"   Reasoning: {candidate['llm_reasoning'][:100]}...")
