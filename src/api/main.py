"""FastAPI backend for the Multilingual RAG system."""

import os
import time
import json
import logging
import asyncio
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import tempfile

# Configure logger
logger = logging.getLogger(__name__)

from fastapi import FastAPI, UploadFile, File, HTTPException, status, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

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
    SessionCreateRequest,
    SessionResponse,
    SessionListResponse,
)
from src.chat_sessions import ChatSessionManager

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
session_manager: Optional[ChatSessionManager] = None


def get_rag_system() -> MultilingualRAG:
    """Get or initialize the RAG system."""
    global rag_system
    if rag_system is None:
        rag_system = MultilingualRAG(
            api_key=settings.gemini_api_key,
            process_images=settings.process_images
        )
    return rag_system


def get_session_manager() -> ChatSessionManager:
    """Get or initialize the session manager."""
    global session_manager
    if session_manager is None:
        session_manager = ChatSessionManager(db_path="./data/chat_sessions.db")
    return session_manager


@app.on_event("startup")
async def startup_event():
    """Initialize the RAG system on startup."""
    get_rag_system()
    get_session_manager()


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
    process_images: bool = True,
):
    """
    Upload and ingest a document into the RAG system.
    
    Args:
        file: Document file to upload
        chunking_strategy: Chunking strategy (structural, legal, recursive, fixed_size)
        process_images: Enable Gemini Vision for image OCR and understanding (default: True)
    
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
            # Get RAG system with specified chunking strategy and image processing
            rag = get_rag_system()
            
            # Update chunking strategy if different from current
            if rag.chunking_strategy != chunking_strategy:
                from src.preprocessing.chunking_strategies import ChunkerFactory, ChunkingStrategy
                rag.chunking_strategy = chunking_strategy
                rag.text_chunker = ChunkerFactory.create(
                    strategy=ChunkingStrategy(chunking_strategy),
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap
                )
            
            # Update image processing setting if different from current
            if rag.document_loader.process_images != process_images:
                rag.document_loader.process_images = process_images
                if process_images and not rag.document_loader.image_processor:
                    # Re-initialize image processor if needed
                    try:
                        from src.ingestion.image_processor import ImageProcessor
                        rag.document_loader.image_processor = ImageProcessor()
                        logger.info("Image processor initialized for this request")
                    except Exception as e:
                        logger.warning(f"Failed to initialize image processor: {e}")
                        process_images = False
            
            # Ingest document in a background task to avoid blocking
            # Use run_in_executor to run the blocking operation
            loop = asyncio.get_event_loop()
            num_chunks, num_images = await loop.run_in_executor(
                None, 
                rag.ingest_document, 
                tmp_path
            )
            
            processing_time = time.time() - start_time
            
            if num_chunks > 0:
                return DocumentUploadResponse(
                    success=True,
                    message=f"Document '{file.filename}' ingested successfully",
                    doc_id=None,  # Single document, no array
                    chunks_created=num_chunks,
                    images_processed=num_images,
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
    
    Supports both English and Arabic queries with optional session context.
    """
    start_time = time.time()
    
    try:
        rag = get_rag_system()
        manager = get_session_manager()
        
        # Get conversation history if session_id is provided
        conversation_history = []
        if request.session_id:
            history = manager.get_conversation_history(request.session_id, limit=10)
            conversation_history = [
                {"role": msg["role"], "content": msg["content"]}
                for msg in history
            ]
        
        # Process query with conversation context
        result = rag.query(
            question=request.question,
            language=request.language,
            top_k=request.top_k,
            conversation_history=conversation_history,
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
        
        # Save messages to session if session_id is provided
        if request.session_id:
            # Save user message
            manager.add_message(
                session_id=request.session_id,
                role="user",
                content=request.question
            )
            
            # Save assistant message with sources
            sources_list = [
                {
                    "source": source.get("source_file", "Unknown"),
                    "page": source.get("page"),
                    "text": source.get("text", "")[:200],  # First 200 chars
                }
                for source in sources
            ]
            manager.add_message(
                session_id=request.session_id,
                role="assistant",
                content=result["answer"],
                sources=sources_list
            )
        
        return QueryResponse(
            answer=result["answer"],
            language=result.get("language", request.language),
            citations=citations,
            retrieved_chunks=retrieved_chunks,
            processing_time=processing_time,
            session_id=request.session_id,
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}",
        )


@app.websocket("/ws/query")
async def websocket_query(websocket: WebSocket):
    """
    WebSocket endpoint for streaming RAG queries.
    
    Protocol:
    - Client sends: {"question": str, "language": str, "top_k": int, "session_id": str | null}
    - Server streams: {"type": "metadata", "sources": [...]}
    - Server streams: {"type": "content", "text": str}
    - Server streams: {"type": "done", "session_id": str}
    - Server sends: {"type": "error", "message": str} on errors
    """
    await websocket.accept()
    
    try:
        rag = get_rag_system()
        manager = get_session_manager()
        
        # Receive query request
        data = await websocket.receive_json()
        question = data.get("question")
        language = data.get("language", "en")
        top_k = data.get("top_k", 10)
        session_id = data.get("session_id")
        
        if not question:
            await websocket.send_json({
                "type": "error",
                "message": "Question is required"
            })
            await websocket.close()
            return
        
        # Get conversation history if session_id is provided
        conversation_history = []
        if session_id:
            history = manager.get_conversation_history(session_id, limit=10)
            conversation_history = [
                {"role": msg["role"], "content": msg["content"]}
                for msg in history
            ]
        
        sources_sent = False
        full_answer = ""
        sources_for_storage = []
        
        # Stream response - run sync generator in executor to not block
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        
        # Get the current event loop
        loop = asyncio.get_event_loop()
        
        # Create a queue to pass chunks from sync generator to async handler
        chunk_queue = asyncio.Queue()
        
        def run_query_stream():
            """Run the synchronous query_stream in a thread."""
            try:
                for text_chunk, sources in rag.query_stream(
                    question=question,
                    language=language,
                    top_k=top_k,
                    conversation_history=conversation_history,
                ):
                    # Put chunks in queue for async consumption
                    asyncio.run_coroutine_threadsafe(
                        chunk_queue.put(("chunk", text_chunk, sources)),
                        loop
                    ).result()
                # Signal completion
                asyncio.run_coroutine_threadsafe(
                    chunk_queue.put(("done", None, None)),
                    loop
                ).result()
            except Exception as e:
                logger.error(f"Error in query_stream: {e}")
                asyncio.run_coroutine_threadsafe(
                    chunk_queue.put(("error", str(e), None)),
                    loop
                ).result()
        
        # Start the sync generator in a thread
        executor = ThreadPoolExecutor(max_workers=1)
        executor.submit(run_query_stream)
        
        # Process chunks from queue
        while True:
            msg_type, text_chunk, sources = await chunk_queue.get()
            
            if msg_type == "error":
                await websocket.send_json({
                    "type": "error",
                    "message": text_chunk
                })
                break
            
            elif msg_type == "done":
                break
            
            elif msg_type == "chunk":
                # Send sources once at the beginning
                if sources and not sources_sent:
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
                    
                    await websocket.send_json({
                        "type": "metadata",
                        "sources": retrieved_chunks,
                        "language": language
                    })
                    sources_sent = True
                    
                    # Store sources for session
                    sources_for_storage = [
                        {
                            "source": source.get("source_file", "Unknown"),
                            "page": source.get("page"),
                            "text": source.get("text", "")[:200],
                        }
                        for source in sources
                    ]
                
                # Send text chunks
                if text_chunk:
                    full_answer += text_chunk
                    await websocket.send_json({
                        "type": "content",
                        "text": text_chunk
                    })
        
        # Save to session if session_id is provided
        if session_id:
            manager.add_message(
                session_id=session_id,
                role="user",
                content=question
            )
            manager.add_message(
                session_id=session_id,
                role="assistant",
                content=full_answer,
                sources=sources_for_storage
            )
        
        # Send completion signal
        completion_data = {"type": "done"}
        if session_id:
            completion_data["session_id"] = session_id
        await websocket.send_json(completion_data)
        
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        try:
            await websocket.send_json({
                "type": "error",
                "message": str(e)
            })
        except:
            pass
    finally:
        try:
            await websocket.close()
        except:
            pass


@app.post("/query/stream", tags=["Query"])
async def query_rag_stream(request: QueryRequest):
    """
    Query the RAG system with streaming response.
    
    Supports both English and Arabic queries with real-time streaming and optional session context.
    """
    try:
        rag = get_rag_system()
        manager = get_session_manager()
        
        # Get conversation history if session_id is provided
        conversation_history = []
        if request.session_id:
            history = manager.get_conversation_history(request.session_id, limit=10)
            conversation_history = [
                {"role": msg["role"], "content": msg["content"]}
                for msg in history
            ]
        
        async def generate():
            """Generate streaming response with sources."""
            sources_sent = False
            full_answer = ""  # Accumulate full answer for session storage
            sources_for_storage = []
            
            for text_chunk, sources in rag.query_stream(
                question=request.question,
                language=request.language,
                top_k=request.top_k,
                conversation_history=conversation_history,
            ):
                # Send sources once at the beginning
                if sources and not sources_sent:
                    # Format sources for frontend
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
                    
                    # Send metadata as first chunk
                    metadata_chunk = {
                        "type": "metadata",
                        "sources": retrieved_chunks,
                        "language": request.language
                    }
                    yield f"data: {json.dumps(metadata_chunk, ensure_ascii=False)}\n\n"
                    sources_sent = True
                    
                    # Store sources for session
                    sources_for_storage = [
                        {
                            "source": source.get("source_file", "Unknown"),
                            "page": source.get("page"),
                            "text": source.get("text", "")[:200],
                        }
                        for source in sources
                    ]
                
                # Send text chunks
                if text_chunk:
                    full_answer += text_chunk  # Accumulate answer
                    data_chunk = {
                        "type": "content",
                        "text": text_chunk
                    }
                    yield f"data: {json.dumps(data_chunk, ensure_ascii=False)}\n\n"
            
            # Save to session if session_id is provided
            if request.session_id:
                # Save user message
                manager.add_message(
                    session_id=request.session_id,
                    role="user",
                    content=request.question
                )
                
                # Save assistant message with sources
                manager.add_message(
                    session_id=request.session_id,
                    role="assistant",
                    content=full_answer,
                    sources=sources_for_storage
                )
            
            # Send completion signal with session_id
            completion_data = {"type": "done"}
            if request.session_id:
                completion_data["session_id"] = request.session_id
            yield f"data: {json.dumps(completion_data)}\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing streaming query: {str(e)}",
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
            strategy = metadata.get("chunking_strategy", "unknown")
            
            if doc_id and doc_id not in doc_map:
                doc_map[doc_id] = {
                    "doc_id": doc_id,
                    "filename": metadata.get("source", "Unknown"),
                    "file_type": Path(metadata.get("source", "")).suffix or "unknown",
                    "upload_date": metadata.get("upload_date", "Unknown"),
                    "chunk_count": 1,
                    "chunking_strategy": strategy,
                }
            elif doc_id:
                doc_map[doc_id]["chunk_count"] += 1
                # Prefer actual chunking strategy over special chunks (overview, image, metadata)
                if strategy not in ["overview", "metadata", "image"] and doc_map[doc_id]["chunking_strategy"] in ["overview", "metadata", "image"]:
                    doc_map[doc_id]["chunking_strategy"] = strategy
        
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


# ============================================================================
# Chat Session Endpoints
# ============================================================================

@app.post("/sessions", response_model=SessionResponse, tags=["Sessions"])
async def create_session(request: SessionCreateRequest):
    """Create a new chat session."""
    try:
        manager = get_session_manager()
        session = manager.create_session(title=request.title)
        
        return SessionResponse(
            session_id=session.session_id,
            title=session.title,
            created_at=session.created_at,
            updated_at=session.updated_at,
            messages=[],
            metadata=session.metadata,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error creating session: {str(e)}",
        )


@app.get("/sessions", response_model=SessionListResponse, tags=["Sessions"])
async def list_sessions(limit: int = 50):
    """List all chat sessions."""
    try:
        manager = get_session_manager()
        sessions = manager.list_sessions(limit=limit)
        
        return SessionListResponse(
            sessions=sessions,
            total_count=len(sessions),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error listing sessions: {str(e)}",
        )


@app.get("/sessions/{session_id}", response_model=SessionResponse, tags=["Sessions"])
async def get_session(session_id: str):
    """Get a specific chat session with all messages."""
    try:
        manager = get_session_manager()
        session = manager.get_session(session_id)
        
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found",
            )
        
        # Convert messages to dict format
        messages = [
            {
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp,
                "sources": msg.sources,
            }
            for msg in session.messages
        ]
        
        return SessionResponse(
            session_id=session.session_id,
            title=session.title,
            created_at=session.created_at,
            updated_at=session.updated_at,
            messages=messages,
            metadata=session.metadata,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting session: {str(e)}",
        )


@app.delete("/sessions/{session_id}", tags=["Sessions"])
async def delete_session(session_id: str):
    """Delete a chat session and all its messages."""
    try:
        manager = get_session_manager()
        success = manager.delete_session(session_id)
        
        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found",
            )
        
        return {"success": True, "message": f"Session '{session_id}' deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error deleting session: {str(e)}",
        )


@app.patch("/sessions/{session_id}", response_model=SessionResponse, tags=["Sessions"])
async def update_session(session_id: str, request: SessionCreateRequest):
    """Update session title."""
    try:
        manager = get_session_manager()
        
        if request.title:
            success = manager.update_session_title(session_id, request.title)
            if not success:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Session '{session_id}' not found",
                )
        
        # Get updated session
        session = manager.get_session(session_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found",
            )
        
        messages = [
            {
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp,
                "sources": msg.sources,
            }
            for msg in session.messages
        ]
        
        return SessionResponse(
            session_id=session.session_id,
            title=session.title,
            created_at=session.created_at,
            updated_at=session.updated_at,
            messages=messages,
            metadata=session.metadata,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error updating session: {str(e)}",
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
