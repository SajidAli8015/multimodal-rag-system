"""Request and response models for the API."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request model for querying the RAG system."""
    
    question: str = Field(..., description="The question to ask", min_length=1)
    language: str = Field(default="auto", description="Language of the question (en, ar, or auto)")
    top_k: int = Field(default=3, description="Number of relevant chunks to retrieve", ge=1, le=10)
    session_id: Optional[str] = Field(None, description="Chat session ID for conversation context")


class Citation(BaseModel):
    """Citation information for a source."""
    
    source: str = Field(..., description="Source document name")
    page: Optional[int] = Field(None, description="Page number if available")
    chunk_id: Optional[str] = Field(None, description="Chunk identifier")


class QueryResponse(BaseModel):
    """Response model for RAG queries."""
    
    answer: str = Field(..., description="The generated answer")
    language: str = Field(..., description="Detected or specified language")
    citations: List[Citation] = Field(default_factory=list, description="Source citations")
    retrieved_chunks: List[dict] = Field(default_factory=list, description="Full retrieved chunks data")
    processing_time: float = Field(..., description="Processing time in seconds")
    session_id: Optional[str] = Field(None, description="Session ID if using chat sessions")


class DocumentUploadResponse(BaseModel):
    """Response model for document upload."""
    
    success: bool = Field(..., description="Whether the upload was successful")
    message: str = Field(..., description="Status message")
    doc_id: Optional[str] = Field(None, description="Document ID if successful")
    chunks_created: int = Field(default=0, description="Number of chunks created")
    images_processed: int = Field(default=0, description="Number of images processed with OCR")
    processing_time: float = Field(..., description="Processing time in seconds")


class DocumentInfo(BaseModel):
    """Information about an ingested document."""
    
    doc_id: str = Field(..., description="Document ID")
    filename: str = Field(..., description="Original filename")
    file_type: str = Field(..., description="File type/extension")
    upload_date: str = Field(..., description="Upload date")
    chunk_count: int = Field(..., description="Number of chunks")
    chunking_strategy: str = Field(..., description="Chunking strategy used")


class DocumentListResponse(BaseModel):
    """Response model for listing documents."""
    
    documents: List[DocumentInfo] = Field(default_factory=list, description="List of documents")
    total_count: int = Field(..., description="Total number of documents")


class DeleteDocumentResponse(BaseModel):
    """Response model for document deletion."""
    
    success: bool = Field(..., description="Whether the deletion was successful")
    message: str = Field(..., description="Status message")


class HealthResponse(BaseModel):
    """Response model for health check."""
    
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    embedding_model: str = Field(..., description="Embedding model name")
    llm_model: str = Field(..., description="LLM model name")
    vector_store: str = Field(..., description="Vector store type")
    document_count: int = Field(..., description="Total documents in system")

# Chat Session Models
class SessionCreateRequest(BaseModel):
    """Request model for creating a new chat session."""
    
    title: Optional[str] = Field(None, description="Optional title for the session")


class SessionResponse(BaseModel):
    """Response model for chat session."""
    
    session_id: str = Field(..., description="Session identifier")
    title: str = Field(..., description="Session title")
    created_at: str = Field(..., description="Creation timestamp")
    updated_at: str = Field(..., description="Last update timestamp")
    messages: List[Dict[str, Any]] = Field(default_factory=list, description="Chat messages")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Session metadata")


class SessionListResponse(BaseModel):
    """Response model for listing chat sessions."""
    
    sessions: List[Dict[str, Any]] = Field(default_factory=list, description="List of sessions")
    total_count: int = Field(..., description="Total number of sessions")
