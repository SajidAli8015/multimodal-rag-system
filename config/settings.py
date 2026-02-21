"""
Configuration management for the RAG system.
"""
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Literal


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Keys
    gemini_api_key: str = Field(..., env="GEMINI_API_KEY")
    
    # Vector Store
    vector_store_type: Literal["chromadb", "milvus", "faiss"] = Field(
        default="chromadb", 
        env="VECTOR_STORE_TYPE"
    )
    vector_store_path: str = Field(
        default="./data/vector_store", 
        env="VECTOR_STORE_PATH"
    )
    
    # Embedding Model
    embedding_model: str = Field(
        default="intfloat/multilingual-e5-large",
        env="EMBEDDING_MODEL"
    )
    embedding_device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu",
        env="EMBEDDING_DEVICE"
    )
    
    # Chunking
    chunk_size: int = Field(default=1500, env="CHUNK_SIZE")  # Increased for better context
    chunk_overlap: int = Field(default=250, env="CHUNK_OVERLAP")  # Increased for continuity
    chunking_strategy: str = Field(
        default="structural",  # Options: fixed_size, structural, recursive, legal
        env="CHUNKING_STRATEGY"
    )
    
    
    # Retrieval
    retrieval_mode: Literal["semantic", "hybrid"] = Field(
        default="hybrid",
        env="RETRIEVAL_MODE"
    )
    top_k_results: int = Field(default=5, env="TOP_K_RESULTS")
    similarity_threshold: float = Field(default=0.7, env="SIMILARITY_THRESHOLD")
    
    # Multimodal / Image Processing
    process_images: bool = Field(
        default=True,
        env="PROCESS_IMAGES",
        description="Enable Gemini Vision for image OCR and understanding"
    )

    # Generation
    max_output_tokens: int = Field(default=1024, env="MAX_OUTPUT_TOKENS")
    temperature: float = Field(default=0.3, env="TEMPERATURE")
    
    # Logging
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_file: str = Field(default="./logs/rag_system.log", env="LOG_FILE")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()
