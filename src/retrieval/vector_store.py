"""
Vector store implementations for storing and retrieving embeddings.
Supports multiple backends: ChromaDB, FAISS, and Milvus.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
import numpy as np
from pathlib import Path
import json

# Vector store backends
import chromadb
from chromadb.config import Settings as ChromaSettings
import faiss

from config import settings
from src.preprocessing import TextChunk

logger = logging.getLogger(__name__)


class VectorStore(ABC):
    """Abstract base class for vector stores."""
    
    @abstractmethod
    def add_chunks(self, chunks: List[TextChunk], embeddings: np.ndarray):
        """Add text chunks with their embeddings to the store."""
        pass
    
    @abstractmethod
    def search(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 5,
        filter_dict: Dict[str, Any] = None
    ) -> List[Tuple[TextChunk, float]]:
        """Search for similar chunks."""
        pass
    
    @abstractmethod
    def delete_by_doc_id(self, doc_id: str):
        """Delete all chunks from a specific document."""
        pass
    
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store."""
        pass


class ChromaDBStore(VectorStore):
    """ChromaDB-based vector store implementation."""
    
    def __init__(self, collection_name: str = "rag_collection", persist_directory: str = None):
        """
        Initialize ChromaDB store.
        
        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist the database
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory or settings.vector_store_path
        
        # Ensure directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        logger.info(f"Initializing ChromaDB at {self.persist_directory}")
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        # self.collection = self.client.get_or_create_collection(
        #     name=collection_name,
        #     metadata={"description": "Multilingual RAG embeddings"}
        # )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "description": "Multilingual RAG embeddings",
                "hnsw:space": "cosine"
    }
)

        
        logger.info(f"ChromaDB collection '{collection_name}' ready")
    
    def add_chunks(self, chunks: List[TextChunk], embeddings: np.ndarray):
        """Add chunks with embeddings to ChromaDB."""
        if len(chunks) == 0:
            return
        
        # Prepare data for ChromaDB
        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        
        # Filter out None values from metadata (ChromaDB doesn't accept None)
        metadatas = []
        for chunk in chunks:
            metadata = {
                **chunk.metadata,
                "doc_id": chunk.doc_id,
                "start_char": str(chunk.start_char),
                "end_char": str(chunk.end_char)
            }
            # Remove None values and convert all values to str, int, float, or bool
            clean_metadata = {
                k: v for k, v in metadata.items() 
                if v is not None and isinstance(v, (str, int, float, bool))
            }
            metadatas.append(clean_metadata)
        
        embeddings_list = embeddings.tolist()
        
        # Add to collection
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings_list
        )
        
        logger.info(f"Added {len(chunks)} chunks to ChromaDB")
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 5,
        filter_dict: Dict[str, Any] = None
    ) -> List[Tuple[TextChunk, float]]:
        """Search for similar chunks in ChromaDB."""
        # Ensure embedding is the right shape
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Perform search
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k,
            where=filter_dict
        )
        
        # Convert results to TextChunk objects with scores
        chunks_with_scores = []
        
        if results['ids'] and len(results['ids'][0]) > 0:
            for idx in range(len(results['ids'][0])):
                chunk = TextChunk(
                    text=results['documents'][0][idx],
                    chunk_id=results['ids'][0][idx],
                    doc_id=results['metadatas'][0][idx]['doc_id'],
                    metadata=results['metadatas'][0][idx],
                    start_char=results['metadatas'][0][idx]['start_char'],
                    end_char=results['metadatas'][0][idx]['end_char']
                )
                
                # ChromaDB returns distances, convert to similarity (1 - distance)
                distance = results['distances'][0][idx]
                similarity = 1.0 - distance
                
                chunks_with_scores.append((chunk, similarity))
        
        return chunks_with_scores
    
    def delete_by_doc_id(self, doc_id: str):
        """Delete all chunks from a specific document."""
        self.collection.delete(where={"doc_id": doc_id})
        logger.info(f"Deleted chunks from document: {doc_id}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": self.collection_name,
            "backend": "chromadb"
        }


class FAISSStore(VectorStore):
    """FAISS-based vector store implementation for high performance."""
    
    def __init__(self, dimension: int = 1024, index_type: str = "IndexFlatIP"):
        """
        Initialize FAISS store.
        
        Args:
            dimension: Embedding dimension
            index_type: Type of FAISS index (IndexFlatIP, IndexIVFFlat, etc.)
        """
        self.dimension = dimension
        self.index_type = index_type
        
        # Create FAISS index
        if index_type == "IndexFlatIP":
            # Inner product index (for normalized vectors, equivalent to cosine)
            self.index = faiss.IndexFlatIP(dimension)
        elif index_type == "IndexFlatL2":
            # L2 distance index
            self.index = faiss.IndexFlatL2(dimension)
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
        
        # Store metadata separately (FAISS only stores vectors)
        self.chunks: List[TextChunk] = []
        self.chunk_id_to_idx: Dict[str, int] = {}
        
        logger.info(f"Initialized FAISS {index_type} with dimension {dimension}")
    
    def add_chunks(self, chunks: List[TextChunk], embeddings: np.ndarray):
        """Add chunks with embeddings to FAISS."""
        if len(chunks) == 0:
            return
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype(np.float32)
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        # Store metadata
        start_idx = len(self.chunks)
        for idx, chunk in enumerate(chunks):
            self.chunks.append(chunk)
            self.chunk_id_to_idx[chunk.chunk_id] = start_idx + idx
        
        logger.info(f"Added {len(chunks)} chunks to FAISS index")
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 5,
        filter_dict: Dict[str, Any] = None
    ) -> List[Tuple[TextChunk, float]]:
        """Search for similar chunks in FAISS."""
        # Ensure embedding is the right shape and type
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype(np.float32)
        
        # Search FAISS index
        scores, indices = self.index.search(query_embedding, top_k)
        
        # Retrieve chunks and apply filters
        chunks_with_scores = []
        
        for idx, score in zip(indices[0], scores[0]):
            if idx < len(self.chunks):  # Valid index
                chunk = self.chunks[idx]
                
                # Apply filters if provided
                if filter_dict:
                    match = all(
                        chunk.metadata.get(key) == value
                        for key, value in filter_dict.items()
                    )
                    if not match:
                        continue
                
                chunks_with_scores.append((chunk, float(score)))
        
        return chunks_with_scores
    
    def delete_by_doc_id(self, doc_id: str):
        """Delete chunks from a specific document (requires rebuilding index)."""
        # Filter out chunks from the document
        self.chunks = [chunk for chunk in self.chunks if chunk.doc_id != doc_id]
        
        # Rebuild chunk_id_to_idx mapping
        self.chunk_id_to_idx = {
            chunk.chunk_id: idx 
            for idx, chunk in enumerate(self.chunks)
        }
        
        logger.warning("FAISS deletion requires index rebuild for full effect")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the index."""
        return {
            "total_chunks": self.index.ntotal,
            "dimension": self.dimension,
            "backend": "faiss",
            "index_type": self.index_type
        }
    
    def save(self, path: str):
        """Save FAISS index and metadata to disk."""
        # Save FAISS index
        faiss.write_index(self.index, f"{path}/index.faiss")
        
        # Save metadata
        metadata = {
            "chunks": [
                {
                    "text": chunk.text,
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "metadata": chunk.metadata,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char
                }
                for chunk in self.chunks
            ],
            "dimension": self.dimension,
            "index_type": self.index_type
        }
        
        with open(f"{path}/metadata.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved FAISS index to {path}")
    
    def load(self, path: str):
        """Load FAISS index and metadata from disk."""
        # Load FAISS index
        self.index = faiss.read_index(f"{path}/index.faiss")
        
        # Load metadata
        with open(f"{path}/metadata.json", 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        self.dimension = metadata['dimension']
        self.index_type = metadata['index_type']
        
        # Reconstruct chunks
        self.chunks = [
            TextChunk(**chunk_data)
            for chunk_data in metadata['chunks']
        ]
        
        # Rebuild chunk_id_to_idx
        self.chunk_id_to_idx = {
            chunk.chunk_id: idx 
            for idx, chunk in enumerate(self.chunks)
        }
        
        logger.info(f"Loaded FAISS index from {path}")


def create_vector_store(store_type: str = None, **kwargs) -> VectorStore:
    """
    Factory function to create vector store instances.
    
    Args:
        store_type: Type of vector store ('chromadb', 'faiss', 'milvus')
        **kwargs: Additional arguments for the store
        
    Returns:
        VectorStore instance
    """
    store_type = store_type or settings.vector_store_type
    
    if store_type == "chromadb":
        # ChromaDB doesn't need dimension parameter - remove it if present
        chroma_kwargs = {k: v for k, v in kwargs.items() if k != 'dimension'}
        return ChromaDBStore(**chroma_kwargs)
    elif store_type == "faiss":
        return FAISSStore(**kwargs)
    else:
        raise ValueError(f"Unsupported vector store type: {store_type}")
