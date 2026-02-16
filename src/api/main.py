"""FastAPI backend for the Multilingual RAG system."""

import os
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.rag_system import MultilingualRAG
from config.settings import settings
from src.api.models import (
    QueryRequest,
    QueryResponse,
    Citation,
    DocumentUploadResponse,
    DocumentInfo,
    DocumentListResponse,
    DeleteDocumentResponse,
    HealthResponse,
)

# Initialize FastAPI app
app = FastAPI(
    title="Multilingual RAG API",
    description="REST API for multilingual document-based question answering with Arabic and English support",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG system (singleton)
rag_system: Optional[MultilingualRAG] = None


def get_rag_system() -> MultilingualRAG:
    """Get or initialize the RAG system."""
    global rag_system
    if rag_system is None:
        rag_system = MultilingualRAG()
    return rag_system


@app.on_event("startup")
async def startup_event():
    """Initialize the RAG system on startup."""
    get_rag_system()


@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Multilingual RAG API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint."""
    try:
        rag = get_rag_system()
        
        # Get document count from vector store
        collection = rag.vector_store.collection
        doc_count = collection.count()
        
        return HealthResponse(
            status="healthy",
            version="1.0.0",
            embedding_model=settings.embedding_model,
            llm_model="models/gemini-2.5-flash",
            vector_store="ChromaDB",
            document_count=doc_count,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Service unhealthy: {str(e)}",
        )


@app.post("/documents/upload", response_model=DocumentUploadResponse, tags=["Documents"])
async def upload_document(
    file: UploadFile = File(...),
    chunking_strategy: str = "structural",
):
    """
    Upload and ingest a document into the RAG system.
    
    Supported formats: PDF, DOCX, DOC, PPTX, HTML, CSV, XLSX, MD, TXT
    """
    start_time = time.time()
    
    try:
        # Validate file extension
        file_ext = Path(file.filename).suffix.lower()
        supported_formats = {".pdf", ".docx", ".doc", ".pptx", ".html", ".csv", ".xlsx", ".md", ".txt"}
        
        if file_ext not in supported_formats:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file format: {file_ext}. Supported: {', '.join(supported_formats)}",
            )
        
        # Save uploaded file temporarily with original filename preserved
        import tempfile
        import shutil
        temp_dir = tempfile.mkdtemp()
        tmp_path = os.path.join(temp_dir, file.filename)
        
        with open(tmp_path, 'wb') as tmp_file:
            content = await file.read()
            tmp_file.write(content)
        
        try:
            # Get RAG system with specified chunking strategy
            rag = get_rag_system()
            
            # Update chunking strategy if needed
            if rag.chunking_strategy != chunking_strategy:
                from src.preprocessing.chunking_strategies import ChunkerFactory, ChunkingStrategy
                rag.chunking_strategy = chunking_strategy
                rag.text_chunker = ChunkerFactory.create(
                    strategy=ChunkingStrategy(chunking_strategy),
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap
                )
            
            # Ingest document (returns number of chunks)
            num_chunks = rag.ingest_document(tmp_path)
            
            processing_time = time.time() - start_time
            
            if num_chunks > 0:
                return DocumentUploadResponse(
                    success=True,
                    message=f"Document '{file.filename}' ingested successfully",
                    doc_id=None,  # Single document, no array
                    chunks_created=num_chunks,
                    processing_time=processing_time,
                )
            else:
                return DocumentUploadResponse(
                    success=False,
                    message=f"Document '{file.filename}' was already ingested (duplicate)",
                    processing_time=processing_time,
                )
                
        finally:
            # Clean up temp file and directory
            try:
                os.unlink(tmp_path)
                os.rmdir(temp_dir)
            except:
                pass
            
    except HTTPException:
        raise
    except Exception as e:
        processing_time = time.time() - start_time
        return DocumentUploadResponse(
            success=False,
            message=f"Error processing document: {str(e)}",
            processing_time=processing_time,
        )


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_rag(request: QueryRequest):
    """
    Query the RAG system with a question.
    
    Supports both English and Arabic queries.
    """
    start_time = time.time()
    
    try:
        rag = get_rag_system()
        
        # Process query
        result = rag.query(
            question=request.question,
            language=request.language,
            top_k=request.top_k,
        )
        
        # Extract citations from sources
        citations = []
        sources = result.get("sources", [])
        for source in sources:
            citations.append(Citation(
                source=source.get("source_file", "Unknown"),
                page=source.get("page"),
                chunk_id=str(source.get("id", "")),
            ))
        
        # Format retrieved_chunks for frontend compatibility
        retrieved_chunks = []
        for source in sources:
            retrieved_chunks.append({
                "text": source.get("text", ""),
                "similarity": source.get("score", 0.0),
                "metadata": {
                    "source": source.get("source_file", "Unknown"),
                    "page": source.get("page"),
                    "chunk_id": str(source.get("id", "")),
                    "chunk_index": source.get("chunk_index", 0),
                }
            })
        
        processing_time = time.time() - start_time
        
        return QueryResponse(
            answer=result["answer"],
            language=result.get("language", request.language),
            citations=citations,
            retrieved_chunks=retrieved_chunks,
            processing_time=processing_time,
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}",
        )


@app.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
async def list_documents():
    """
    List all ingested documents in the system.
    """
    try:
        rag = get_rag_system()
        collection = rag.vector_store.collection
        
        # Get all unique document IDs and metadata
        results = collection.get(include=["metadatas"])
        
        # Extract unique documents
        doc_map = {}
        for metadata in results.get("metadatas", []):
            # Skip metadata chunks when building document list
            if metadata.get("is_metadata_chunk"):
                continue
                
            doc_id = metadata.get("doc_id")
            if doc_id and doc_id not in doc_map:
                doc_map[doc_id] = {
                    "doc_id": doc_id,
                    "filename": metadata.get("source", "Unknown"),
                    "file_type": Path(metadata.get("source", "")).suffix or "unknown",
                    "upload_date": metadata.get("upload_date", "Unknown"),
                    "chunk_count": 1,
                    "chunking_strategy": metadata.get("chunking_strategy", "unknown"),
                }
            elif doc_id:
                doc_map[doc_id]["chunk_count"] += 1
        
        documents = [DocumentInfo(**doc_info) for doc_info in doc_map.values()]
        
        return DocumentListResponse(
            documents=documents,
            total_count=len(documents),
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error listing documents: {str(e)}",
        )


@app.delete("/documents", response_model=DeleteDocumentResponse, tags=["Documents"])
async def clear_all_documents():
    """
    Clear all documents from the database.
    """
    try:
        rag = get_rag_system()
        collection = rag.vector_store.collection
        
        # Get count before deletion
        count_before = collection.count()
        
        if count_before == 0:
            return DeleteDocumentResponse(
                success=True,
                message="Database is already empty",
            )
        
        # Delete all documents
        results = collection.get()
        if results.get("ids"):
            collection.delete(ids=results["ids"])
        
        return DeleteDocumentResponse(
            success=True,
            message=f"Successfully cleared database - Removed {count_before} chunks",
        )
        
    except Exception as e:
        return DeleteDocumentResponse(
            success=False,
            message=f"Error clearing database: {str(e)}",
        )


@app.delete("/documents/{doc_id}", response_model=DeleteDocumentResponse, tags=["Documents"])
async def delete_document(doc_id: str):
    """
    Delete a document and all its chunks from the system.
    """
    try:
        rag = get_rag_system()
        collection = rag.vector_store.collection
        
        # Get all IDs with this doc_id
        results = collection.get(
            where={"doc_id": doc_id},
            include=["metadatas"],
        )
        
        if not results.get("ids"):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found",
            )
        
        # Delete all chunks for this document
        collection.delete(where={"doc_id": doc_id})
        
        return DeleteDocumentResponse(
            success=True,
            message=f"Document '{doc_id}' and {len(results['ids'])} chunks deleted successfully",
        )
        
    except HTTPException:
        raise
    except Exception as e:
        return DeleteDocumentResponse(
            success=False,
            message=f"Error deleting document: {str(e)}",
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
