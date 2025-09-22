import os
import time
import logging
from pathlib import Path
from typing import Optional, Dict, Tuple
from .text_extractor import ImprovedTextExtractor
from models.candidate_profile import CandidateData, CandidateProfile
from langchain_groq import ChatGroq
from pydantic import SecretStr

logger = logging.getLogger(__name__)

class ImprovedCVParser:
    """Enhanced CV parser with better text extraction and validation"""

    def __init__(self, groq_api_key: str, model_name: str = "moonshotai/kimi-k2-instruct-0905"):
        self.llm = ChatGroq(
            api_key=SecretStr(groq_api_key),
            model=model_name,
            temperature=0.1
        )
        self.structured_llm = self.llm.with_structured_output(CandidateData)
        self.text_extractor = ImprovedTextExtractor()
        self.last_request_time = 0
        self.min_request_interval = 1.0

    def parse_cv_with_validation(self, file_path: str) -> Tuple[Optional[CandidateProfile], Dict]:
        text, metadata = self.text_extractor.extract_text(file_path)

        if not text:
            return None, metadata

        # Rate limit
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)

        try:
            raw_data = self.structured_llm.invoke(text)
            candidate_data = CandidateData.model_validate(raw_data)  # ✅ ensure correct typing
            self.last_request_time = time.time()

            if not candidate_data.name or not candidate_data.skills:
                raise ValueError("Invalid parsed data")

            profile = CandidateProfile(
                name=candidate_data.name or "Unknown",
                skills=candidate_data.skills,
                projects=candidate_data.projects,
                years_experience=candidate_data.years_experience or 0,
                companies=candidate_data.companies,
                certifications=candidate_data.certifications,
                education=candidate_data.education,
                location=candidate_data.location or "Not specified",
                email=candidate_data.email or "Not specified",
                phone=candidate_data.phone or "Not specified",
                summary=candidate_data.summary or "No summary available"
            )
            metadata["parsed"] = True
            return profile, metadata

        except Exception as e:
            logger.error(f"Parsing failed: {e}")
            metadata.update({"status": "parse_failed", "error": str(e)})
            return None, metadata

