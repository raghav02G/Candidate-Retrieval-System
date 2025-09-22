import logging
from typing import List, Dict, Any, Optional
from pydantic import SecretStr
from langchain_groq import ChatGroq
from parsers.cv_parser import ImprovedCVParser
from retrieval.qdrant_store import QdrantVectorStore
from langchain_core.messages import SystemMessage, HumanMessage
from models.candidate_profile import CandidateProfile, JobRequirements, CandidateRanking

logger = logging.getLogger(__name__)

class CVMatcher:
    """Main CV matching system with LangChain Groq LLM reranking"""

    def __init__(
        self,
        groq_api_key: str,
        qdrant_url: str = "http://localhost:6333",
        model_name: str = "moonshotai/kimi-k2-instruct-0905",
    ):
        self.vector_store = QdrantVectorStore(qdrant_url)
        self.llm = ChatGroq(
            api_key=SecretStr(groq_api_key), model=model_name, temperature=0.1
        )
        self.ranking_llm = self.llm.with_structured_output(CandidateRanking)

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
        preferred_skills: Optional[List[str]] = None,
        min_experience: int = 0,
        preferred_experience: int = 5,
        location: Optional[str] = None,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Find and rank best candidates for a job"""

        if preferred_skills is None:
            preferred_skills = []

        # Fix: Create JobRequirements object properly
        # Method 1: If JobRequirements is a dataclass, use positional or named arguments
        job_req = None
        try:
            # Try creating with named arguments (if it's a dataclass with proper __init__)
            job_req = JobRequirements(
                required_skills=required_skills,
                preferred_skills=preferred_skills,
                min_experience=min_experience,
                preferred_experience=preferred_experience,
                location=location
            )
        except TypeError:
            # If that doesn't work, try with all required fields
            try:
                job_req = JobRequirements(
                    required_skills=required_skills,
                    preferred_skills=preferred_skills,
                    min_experience=min_experience,
                    preferred_experience=preferred_experience,
                    location=location,
                    education_level=None  # Add this if it's required
                )
            except TypeError:
                # Fallback: Create a simple object with the needed attributes
                class SimpleJobRequirements:
                    def __init__(self):
                        self.required_skills = required_skills
                        self.preferred_skills = preferred_skills
                        self.min_experience = min_experience
                        self.preferred_experience = preferred_experience
                        self.location = location
                        self.education_level = None
                
                job_req = SimpleJobRequirements()

        # Stage 1: Vector search with metadata filtering
        candidates = self.vector_store.search_candidates(job_req, top_k=top_k) # type: ignore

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