# models/candidate_profile.py
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from dataclasses import dataclass
import uuid

# Pydantic models for structured outputs
class CompanyInfo(BaseModel):
    """Company information structure"""
    name: str = Field(description="Company name")
    tenure: int = Field(description="Years worked at the company")
    role: str = Field(description="Job title/role at the company")

class CandidateData(BaseModel):
    """Structured candidate information extracted from CV"""
    name: str = Field(description="Full name of the candidate")
    skills: List[str] = Field(description="List of technical skills, normalized")
    projects: List[str] = Field(description="List of project descriptions")
    years_experience: int = Field(description="Total years of professional experience")
    companies: List[CompanyInfo] = Field(description="List of companies worked at")
    certifications: List[str] = Field(description="List of professional certifications")
    education: str = Field(description="Highest education degree")
    location: str = Field(description="Current location")
    email: str = Field(description="Email address")
    phone: str = Field(description="Phone number")
    summary: str = Field(description="Professional summary")

class CandidateRanking(BaseModel):
    """LLM-based candidate ranking structure"""
    ranked_candidate_indices: List[int] = Field(description="List of candidate indices ranked from best to worst")
    reasoning: str = Field(description="Brief explanation of the ranking rationale")

# Use Pydantic BaseModel instead of dataclass for JobRequirements
class JobRequirements(BaseModel):
    """Structure for job requirements - using Pydantic for better compatibility"""
    required_skills: List[str] = Field(description="List of required skills")
    preferred_skills: List[str] = Field(default_factory=list, description="List of preferred skills")
    min_experience: int = Field(default=0, description="Minimum years of experience required")
    preferred_experience: int = Field(default=5, description="Preferred years of experience")
    location: Optional[str] = Field(default=None, description="Job location")
    education_level: Optional[str] = Field(default=None, description="Required education level")

# Keep dataclass version for internal use
@dataclass
class CandidateProfile:
    """Internal structure for candidate information"""
    name: str
    skills: List[str]
    projects: List[str]
    years_experience: int
    companies: List[Dict[str, Any]]
    certifications: List[str]
    education: str
    location: str
    email: str
    phone: str
    summary: str

    # def __post_init__(self):
    #     """Ensure candidate_id is set"""
    #     if not self.candidate_id:
    #         self.candidate_id = str(uuid.uuid4())

# Alternative: If you prefer to keep JobRequirements as dataclass, use this version
from dataclasses import dataclass, field

@dataclass
class JobRequirementsDataClass:
    """Alternative dataclass version of JobRequirements"""
    required_skills: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    min_experience: int = 0
    preferred_experience: int = 5
    location: Optional[str] = None
    education_level: Optional[str] = None

class JobInfo(BaseModel):
    job_description: str = Field(
        ...,
        description="A textual description of the job role, responsibilities, and requirements."
    )
    required_skills: Optional[List[str]] = Field(
        ...,
        description="A list of skills that are mandatory for the candidate to have."
    )
    preferred_skills: Optional[List[str]] = Field(
        ...,
        description="A list of skills that are nice-to-have but not mandatory."
    )
    min_experience: Optional[int] = Field(
        description="The minimum number of years of relevant experience required for the role."
    )
    preferred_experience: Optional[int] = Field(
        description="The ideal number of years of experience for the candidate."
    )