import logging
from typing import List, Dict, Any
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer
from models.candidate_profile import CandidateProfile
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
from datetime import datetime
from models.candidate_profile import JobRequirements
logger = logging.getLogger(__name__)

class QdrantVectorStore:
    """Qdrant vector database manager for CV storage and retrieval"""

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "cv_candidates_new",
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
                id=str(uuid.uuid4()), vector=embedding, payload=payload
            )

            self.client.upsert(collection_name=self.collection_name, points=[point])

            logger.info(f"Added candidate: {profile.name}")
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