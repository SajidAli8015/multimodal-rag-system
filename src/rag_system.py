"""
Main RAG system orchestration module.
Brings together all components into a unified interface.
"""
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from config import settings
# Use Docling-based document loader for better parsing
from src.ingestion.document_loader_docling import DocumentLoader, Document
from src.preprocessing import TextNormalizer, TextChunk
from src.preprocessing.text_processor import TextChunker as LegacyChunker
from src.preprocessing.chunking_strategies import ChunkerFactory, ChunkingStrategy
from src.embeddings import EmbeddingGenerator, MultilingualEmbedder
from src.retrieval import create_vector_store, SemanticRetriever, HybridRetriever
from src.generation import AnswerGenerator, GeneratedAnswer, CitationFormatter
from src.utils import setup_logging

logger = logging.getLogger(__name__)


class MultilingualRAG:
    """
    Main RAG system for multilingual document Q&A.
    Supports English and Arabic text and tables.
    """
    
    def __init__(
        self,
        vector_store_type: str = None,
        embedding_model: str = None,
        use_hybrid_search: bool = True,
        api_key: str = None,
        chunking_strategy: str = None
    ):
        """
        Initialize the RAG system.
        
        Args:
            vector_store_type: Type of vector store ('chromadb', 'faiss')
            embedding_model: Name of the embedding model
            use_hybrid_search: Whether to use hybrid retrieval
            api_key: Gemini API key
            chunking_strategy: Chunking strategy to use (fixed_size, structural, recursive, legal)
        """
        # Setup logging
        setup_logging(settings.log_level, settings.log_file)
        logger.info("Initializing Multilingual RAG System")
        
        # Initialize components
        self.document_loader = DocumentLoader()
        self.text_normalizer = TextNormalizer()
        
        # Chunking strategy
        self.chunking_strategy = chunking_strategy or settings.chunking_strategy
        logger.info(f"Using chunking strategy: {self.chunking_strategy}")
        self.text_chunker = ChunkerFactory.create(
            strategy=ChunkingStrategy(self.chunking_strategy),
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )
        
        # Embeddings - single instance to avoid loading model twice
        self.embedding_generator = EmbeddingGenerator(model_name=embedding_model)
        
        # Vector store
        self.vector_store = create_vector_store(
            store_type=vector_store_type,
            dimension=self.embedding_generator.embedding_dim
        )
        
        # Retriever
        if settings.retrieval_mode == "hybrid":
            self.retriever = HybridRetriever(
                vector_store=self.vector_store,
                embedding_generator=self.embedding_generator,
                top_k=settings.top_k_results,
                similarity_threshold=settings.similarity_threshold
    )
        else:
            self.retriever = SemanticRetriever(
                vector_store=self.vector_store,
                embedding_generator=self.embedding_generator,
                top_k=settings.top_k_results,
                similarity_threshold=settings.similarity_threshold
    )
    
        logger.info(f"Retrieval mode: {settings.retrieval_mode}")
        logger.info(f"Retriever class: {type(self.retriever).__name__}")

        
        # Answer generator
        self.answer_generator = AnswerGenerator(api_key=api_key)
        
        # State tracking
        self.indexed_documents: List[str] = []
        
        logger.info("RAG system initialized successfully")
    
    def ingest_document(self, file_path: str) -> int:
        """
        Ingest a single document into the system.
        
        Args:
            file_path: Path to the document
            
        Returns:
            Number of chunks created
        """
        logger.info(f"Ingesting document: {file_path}")
        
        # Load document
        documents = self.document_loader.load_file(file_path)
        
        # Process and index
        total_chunks = 0
        for doc in documents:
            chunks = self._process_document(doc)
            total_chunks += len(chunks)
        
        self.indexed_documents.append(file_path)
        logger.info(f"Ingested {file_path}: {total_chunks} chunks created")
        
        return total_chunks
    
    def ingest_directory(self, directory_path: str, recursive: bool = True) -> int:
        """
        Ingest all documents from a directory.
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to search subdirectories
            
        Returns:
            Total number of chunks created
        """
        logger.info(f"Ingesting directory: {directory_path}")
        
        # Load documents
        documents = self.document_loader.load_directory(directory_path, recursive)
        
        # Process and index
        total_chunks = 0
        for doc in documents:
            chunks = self._process_document(doc)
            total_chunks += len(chunks)
        
        logger.info(f"Ingested directory: {total_chunks} chunks created from {len(documents)} documents")
        
        return total_chunks
    
    def _process_document(self, document: Document) -> List[TextChunk]:
        """Process a document: normalize, chunk, embed, and index."""
        # Check for duplicate document
        existing_ids = set()
        if hasattr(self.vector_store, 'collection'):
            try:
                existing_data = self.vector_store.collection.get()
                if existing_data and 'metadatas' in existing_data:
                    existing_ids = {meta.get('doc_id') for meta in existing_data['metadatas'] if meta.get('doc_id')}
            except:
                pass  # Vector store might be empty
        
        if document.doc_id in existing_ids:
            # Find existing strategy for this doc_id (from any chunk metadata)
            existing_strategy = None
            for meta in existing_data.get("metadatas", []):
                if meta and meta.get("doc_id") == document.doc_id:
                    existing_strategy = meta.get("chunking_strategy")
                    break

            if existing_strategy == self.chunking_strategy:
                logger.info(
                    f"Skipping duplicate document (same strategy): {document.doc_id} "
                    f"[strategy={existing_strategy}]"
        )
                return []

        # Different strategy -> overwrite (delete old chunks then re-index)
            logger.info(
                f"Re-indexing document with new strategy: {document.doc_id} "
                f"[old={existing_strategy}, new={self.chunking_strategy}]"
    )
            self.vector_store.collection.delete(where={"doc_id": document.doc_id})

        
        # For multilingual embeddings (E5), we should NOT heavily normalize text
        # as it breaks semantic matching. Only light cleaning.
        # Remove excessive whitespace but keep original text structure
        cleaned_text = ' '.join(document.content.split())
        
        # Chunk text
        chunks = self.text_chunker.chunk_text(
            text=cleaned_text,
            doc_id=document.doc_id,
            metadata={
                **document.metadata,
                "source": document.source,
                "language": document.language,
                "element_type": document.element_type,
                "chunking_strategy": self.chunking_strategy
            }
        )
        
        if not chunks:
            return []
        
        # Generate embeddings
        chunk_texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_generator.encode_documents(
            chunk_texts,
            show_progress=False
        )
        
        # Add to vector store
        self.vector_store.add_chunks(chunks, embeddings)
        
        return chunks
    
    def query(
        self,
        question: str,
        language: str = None,
        top_k: int = None,
        return_format: str = "text"
    ) -> Dict[str, Any]:
        """
        Query the RAG system.
        
        Args:
            question: User's question
            language: Response language ('en', 'ar', or None for auto-detect)
            top_k: Number of chunks to retrieve
            return_format: Format of response ('text', 'json', 'markdown')
            
        Returns:
            Dictionary with answer and metadata
        """
        logger.info(f"Processing query: {question}")
        
        # Normalize language parameter
        if language == "Auto":
            language = None
        
        # Auto-detect language if not specified
        if language is None:
            language = self._detect_query_language(question)
        
        # Map full names to codes
        language_map = {"English": "en", "Arabic": "ar"}
        language = language_map.get(language, language)
        
        # Retrieve relevant chunks
        retrieved_chunks = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            language=language
        )
        
        logger.info(f"Retrieved {len(retrieved_chunks)} relevant chunks")
        
        # Generate answer
        answer = self.answer_generator.generate_answer(
            query=question,
            retrieved_chunks=retrieved_chunks,
            language=language
        )
        
        # Format response
        if return_format == "json":
            formatted = CitationFormatter.format_answer_as_json(answer)
        elif return_format == "markdown":
            formatted = CitationFormatter.format_answer_as_markdown(answer)
        else:
            formatted = CitationFormatter.format_answer_with_citations(answer)
        
        return {
            "answer": answer.answer,
            "sources": answer.sources,
            "formatted_response": formatted,
            "query": question,
            "language": language,
            "num_sources": len(answer.sources)
        }
    
    def batch_query(
        self,
        questions: List[str],
        language: str = None
    ) -> List[Dict[str, Any]]:
        """
        Process multiple queries in batch.
        
        Args:
            questions: List of questions
            language: Response language
            
        Returns:
            List of query results
        """
        results = []
        for question in questions:
            result = self.query(question, language)
            results.append(result)
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the RAG system."""
        vector_stats = self.vector_store.get_stats()
        
        return {
            "indexed_documents": len(self.indexed_documents),
            "vector_store": vector_stats,
            "embedding_model": self.embedding_generator.model_name,
            "embedding_dimension": self.embedding_generator.embedding_dim
        }
    
    def delete_document(self, doc_id: str):
        """
        Delete a document from the system.
        
        Args:
            doc_id: Document identifier
        """
        self.vector_store.delete_by_doc_id(doc_id)
        logger.info(f"Deleted document: {doc_id}")
    
    @staticmethod
    def _detect_query_language(query: str) -> str:
        """Detect if query is in Arabic or English."""
        arabic_chars = sum(1 for c in query if '\u0600' <= c <= '\u06FF')
        total_chars = len([c for c in query if c.isalpha()])
        
        if total_chars == 0:
            return "en"
        
        arabic_ratio = arabic_chars / total_chars
        return "ar" if arabic_ratio > 0.3 else "en"


class RAGPipeline:
    """
    Simplified pipeline interface for common use cases.
    """
    
    def __init__(self, data_directory: str = None):
        """
        Initialize RAG pipeline.
        
        Args:
            data_directory: Directory containing documents to ingest
        """
        self.rag = MultilingualRAG()
        
        if data_directory:
            self.rag.ingest_directory(data_directory)
    
    def ask(self, question: str, language: str = None) -> str:
        """
        Simple question-answering interface.
        
        Args:
            question: User's question
            language: Response language
            
        Returns:
            Answer text
        """
        result = self.rag.query(question, language, return_format="text")
        return result["formatted_response"]
    
    def add_documents(self, path: str):
        """
        Add documents to the system.
        
        Args:
            path: Path to file or directory
        """
        path_obj = Path(path)
        
        if path_obj.is_file():
            self.rag.ingest_document(str(path))
        elif path_obj.is_dir():
            self.rag.ingest_directory(str(path))
        else:
            raise ValueError(f"Invalid path: {path}")
