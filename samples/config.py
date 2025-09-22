import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-api-key-here")

    # Qdrant Configuration
    QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", None)  # For cloud Qdrant
    COLLECTION_NAME = "cv_candidates"

    # Embedding Model
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    # Search Configuration
    DEFAULT_TOP_K = 20
    FINAL_TOP_K = 5

    # Scoring Weights
    SIMILARITY_WEIGHT = 0.4
    SKILLS_WEIGHT = 0.3
    EXPERIENCE_WEIGHT = 0.3
