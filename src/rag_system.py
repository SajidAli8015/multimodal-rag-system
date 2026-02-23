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
        chunking_strategy: str = None,
        process_images: bool = True
    ):
        """
        Initialize the RAG system.
        
        Args:
            vector_store_type: Type of vector store ('chromadb', 'faiss')
            embedding_model: Name of the embedding model
            use_hybrid_search: Whether to use hybrid retrieval
            api_key: Gemini API key
            chunking_strategy: Chunking strategy to use (fixed_size, structural, recursive, legal)
            process_images: Whether to process images with Gemini Vision (default: True)
        """
        # Setup logging
        setup_logging(settings.log_level, settings.log_file)
        logger.info("Initializing Multilingual RAG System")
        
        # Initialize components
        self.document_loader = DocumentLoader(process_images=process_images, gemini_api_key=api_key)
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
    
    def ingest_document(self, file_path: str) -> tuple[int, int]:
        """
        Ingest a single document into the system.
        
        Args:
            file_path: Path to the document
            
        Returns:
            Tuple of (number of chunks created, number of images processed)
        """
        logger.info(f"Ingesting document: {file_path}")
        
        # Load document
        documents = self.document_loader.load_file(file_path)
        
        # Separate main document from image documents
        main_doc = None
        image_docs = []
        
        for doc in documents:
            if doc.element_type == 'image':
                image_docs.append(doc)
            else:
                main_doc = doc
        
        # Process main document (with chunking, overview, etc.)
        total_chunks = 0
        if main_doc:
            chunks = self._process_document(main_doc)
            total_chunks += len(chunks)
        
        # Add image documents directly as single chunks (no further chunking needed)
        total_images = 0
        if image_docs:
            total_images = len(image_docs)
            image_chunks = self._process_image_documents(image_docs)
            total_chunks += len(image_chunks)
        
        self.indexed_documents.append(file_path)
        logger.info(f"Ingested {file_path}: {total_chunks} chunks created, {total_images} images processed")
        
        return total_chunks, total_images
    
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
        
                # Create special chunks
        metadata_chunk = self._create_metadata_chunk(document, chunks)
        overview_chunk = self._create_overview_chunk(document, chunks)

        special_chunks = [metadata_chunk]
        if overview_chunk is not None:
            special_chunks.append(overview_chunk)

        # Generate embeddings for content chunks + special chunks
        all_chunks = chunks + special_chunks


        chunk_texts = [chunk.text for chunk in all_chunks]
        embeddings = self.embedding_generator.encode_documents(
            chunk_texts,
            show_progress=False
        )
        
        # Add all chunks to vector store
        self.vector_store.add_chunks(all_chunks, embeddings)
        
        logger.info(
            f"Indexed {len(chunks)} content chunks + {len(special_chunks)} special chunks "
            f"for {document.doc_id}"
        )

        
        return chunks
    
    def _process_image_documents(self, image_docs: List[Document]) -> List[TextChunk]:
        """
        Process image documents by adding them directly as chunks (no further chunking needed).
        Images are already processed by Gemini Vision and contain OCR text + descriptions.
        
        Args:
            image_docs: List of image Document objects
            
        Returns:
            List of TextChunks created from images
        """
        from src.preprocessing import TextChunk
        
        if not image_docs:
            return []
        
        image_chunks = []
        for idx, img_doc in enumerate(image_docs):
            # Create a single chunk from the image document
            chunk = TextChunk(
                text=img_doc.content,
                chunk_id=f"{img_doc.doc_id}_img_{idx}",
                doc_id=img_doc.doc_id,
                metadata={
                    **img_doc.metadata,
                    "chunk_index": idx,
                    "chunking_strategy": "image",  # Mark as image chunk
                    "source": img_doc.source,
                    "language": img_doc.language,
                    "element_type": "image"
                },
                start_char=0,
                end_char=len(img_doc.content)
            )
            image_chunks.append(chunk)
        
        # Generate embeddings for image chunks
        chunk_texts = [chunk.text for chunk in image_chunks]
        embeddings = self.embedding_generator.encode_documents(
            chunk_texts,
            show_progress=False
        )
        
        # Add to vector store
        self.vector_store.add_chunks(image_chunks, embeddings)
        
        logger.info(f"Indexed {len(image_chunks)} image chunks for {image_docs[0].doc_id}")
        
        return image_chunks
    
    def _create_metadata_chunk(self, document: Document, chunks: List[TextChunk]) -> TextChunk:
        """
        Create a special metadata chunk containing document summary and structural information.
        This allows the system to answer questions about document structure (e.g., "how many articles are in law.pdf").
        
        Args:
            document: The source document
            chunks: List of content chunks already created
            
        Returns:
            TextChunk with metadata summary
        """
        from src.preprocessing import TextChunk
        
        metadata = document.metadata
        file_name = metadata.get('file_name', 'unknown')
        
        # Build comprehensive metadata summary with natural language for better semantic matching
        summary_parts = [
            f"DOCUMENT METADATA AND SUMMARY FOR: {file_name}",
            f"This is a comprehensive summary and metadata for the document: {file_name}",
            f"Document ID: {document.doc_id}",
            f"File Type: {metadata.get('file_type', 'unknown')}",
            "",
            "=== DOCUMENT STATISTICS AND STRUCTURE ==="
        ]
        
        # Add structural information with natural language variants for better retrieval
        page_count = metadata.get('page_count')
        if page_count:
            summary_parts.append(f"Total Pages: {page_count} pages")
            summary_parts.append(f"The document has {page_count} pages in total.")
        
        section_count = metadata.get('section_count')
        if section_count:
            summary_parts.append(f"Total Sections/Articles: {section_count}")
            summary_parts.append(f"The document contains {section_count} sections or articles.")
        
        heading_count = metadata.get('heading_count')
        if heading_count:
            summary_parts.append(f"Total Headings: {heading_count}")
            summary_parts.append(f"There are {heading_count} headings in this document.")
        
        table_count = metadata.get('table_count')
        if table_count:
            summary_parts.append(f"Total Tables: {table_count}")
            summary_parts.append(f"The document includes {table_count} tables.")
        
        figure_count = metadata.get('figure_count')
        if figure_count:
            summary_parts.append(f"Total Figures/Images: {figure_count}")
            summary_parts.append(f"There are {figure_count} figures or images in the document.")
        
        list_count = metadata.get('list_count')
        if list_count:
            summary_parts.append(f"Total Lists: {list_count}")
            summary_parts.append(f"The document has {list_count} list items.")
        
        citation_count = metadata.get('citation_count')
        if citation_count:
            summary_parts.append(f"Total Citations: {citation_count}")
            summary_parts.append(f"The document contains {citation_count} citations (e.g., [1], [2], [3], etc.).")
            summary_parts.append(f"Number of citations in the paper: {citation_count}")
            summary_parts.append(f"How many citations: {citation_count} citations found.")
        
        reference_count = metadata.get('reference_count')
        if reference_count:
            summary_parts.append(f"Total References: {reference_count}")
            summary_parts.append(f"The document has {reference_count} references in the bibliography.")
        
        paragraph_count = metadata.get('paragraph_count')
        if paragraph_count:
            summary_parts.append(f"Total Paragraphs: {paragraph_count}")
            summary_parts.append(f"The document contains {paragraph_count} paragraphs.")
        
        word_count = metadata.get('word_count')
        if word_count:
            summary_parts.append(f"Total Words: {word_count}")
            summary_parts.append(f"The document has approximately {word_count} words.")
        
        content_length = metadata.get('content_length')
        if content_length:
            summary_parts.append(f"Content Length: {content_length} characters")
        
        # Add element type breakdown
        element_types = metadata.get('element_types', {})
        if element_types:
            summary_parts.append("\n=== DOCUMENT STRUCTURE ===")
            for elem_type, count in sorted(element_types.items(), key=lambda x: x[1], reverse=True):
                summary_parts.append(f"  - {elem_type}: {count}")
        
        # Add main sections/chapters
        main_sections = metadata.get('main_sections', [])
        if main_sections:
            summary_parts.append("\n=== MAIN SECTIONS/CHAPTERS ===")
            for i, section in enumerate(main_sections, 1):
                summary_parts.append(f"  {i}. {section}")
        
        # Add chunk information
        summary_parts.append(f"\n=== INDEXING INFORMATION ===")
        summary_parts.append(f"Total Content Chunks: {len(chunks)}")
        
        # Add brief content preview (first chunk preview)
        if chunks:
            preview = chunks[0].text[:200].strip()
            summary_parts.append(f"\nContent Preview: {preview}...")
        
        metadata_text = "\n".join(summary_parts)
        
        # Create metadata chunk
        metadata_chunk = TextChunk(
            text=metadata_text,
            chunk_id=f"{document.doc_id}_METADATA",
            doc_id=document.doc_id,
            start_char=0,
            end_char=len(metadata_text),
            metadata={
                **metadata,
                "source": document.source,
                "language": document.language,
                "element_type": "document_metadata",
                "chunking_strategy": "metadata",
                "is_metadata_chunk": True,
                "chunk_index": -1  # Special index for metadata
            }
        )
        
        return metadata_chunk
    
    def _create_overview_chunk(self, document: Document, chunks: List[TextChunk]) -> Optional[TextChunk]:
            """
            Create an LLM-generated, document-level overview chunk (purpose/summary/topics).
            Approach: try full document first; if too large or LLM fails, fall back to truncated text.
            """
            metadata = document.metadata or {}
            file_name = metadata.get("file_name", metadata.get("source", "unknown"))

            # Prefer full parsed document content
            doc_text = (document.content or "").strip()

            # Fallback: reconstruct from chunks (rarely needed)
            if not doc_text:
                doc_text = "\n\n".join([(c.text or "").strip() for c in chunks if (c.text or "").strip()])

            if not doc_text:
                return None

            headings = metadata.get("main_sections") or []
            #language = document.language or metadata.get("language", "en") or "en"

            # Detect language from content (override incorrect defaults)
            text_for_lang = doc_text[:5000]  # sample for speed
            arabic_chars = sum(1 for ch in text_for_lang if '\u0600' <= ch <= '\u06FF' or '\u0750' <= ch <= '\u077F' or '\u08A0' <= ch <= '\u08FF')
            latin_chars = sum(1 for ch in text_for_lang if ('A' <= ch <= 'Z') or ('a' <= ch <= 'z'))

            # If Arabic dominates, treat as Arabic
            if arabic_chars > 0 and arabic_chars >= max(50, 2 * latin_chars):
                language = "ar"
            else:
                language = "en"

            logger.info(f"[OVERVIEW] Detected language={language} (arabic_chars={arabic_chars}, latin_chars={latin_chars})")


            def _call_overview(text: str) -> Dict[str, Any]:
                return self.answer_generator.generate_document_overview(
                    doc_id=document.doc_id,
                    excerpts=[text],
                    headings=headings,
                    language=language,
                )

            # 1) Try full document
            overview_data: Dict[str, Any] = {}

            logger.info(f"[OVERVIEW] Generating overview for doc_id={document.doc_id}")
            logger.debug(f"[OVERVIEW] Text length: {len(doc_text)} characters")
            logger.debug(f"[OVERVIEW] Headings passed: {headings}")


            try:
                overview_data = _call_overview(doc_text)
                
                logger.info(f"[OVERVIEW] LLM returned keys: {list(overview_data.keys()) if overview_data else 'EMPTY'}")
                logger.debug(f"[OVERVIEW] Full overview JSON: {overview_data}")


            except Exception as e:
                logger.warning(f"Overview generation failed for full doc {document.doc_id}: {e}")

            # 2) Fallback: truncate if empty/failed
            if not overview_data:
                max_chars = 30000  # can later move to settings/.env
                truncated = doc_text[:max_chars]
                try:
                    overview_data = _call_overview(truncated)
                    if overview_data:
                        logger.info(f"Overview generated using truncated text for {document.doc_id} (max_chars={max_chars})")
                except Exception as e:
                    logger.warning(f"Overview generation failed even with truncation for {document.doc_id}: {e}")
                    return None

            if not overview_data:
                return None
            

            # ---------------------------------------------------------
            # DEBUG: Persist overview LLM input/output for inspection
            # This writes one JSON record per ingested document.
            # Useful for verifying what the LLM returned.
            # ---------------------------------------------------------
            try:
                import os
                import json
                from datetime import datetime

                debug_dir = os.path.join("data", "debug")
                os.makedirs(debug_dir, exist_ok=True)

                debug_file = os.path.join(debug_dir, "overview_debug.jsonl")

                debug_record = {
                    "timestamp_utc": datetime.utcnow().isoformat() + "Z",
                    "doc_id": document.doc_id,
                    "file_name": file_name,
                    "language": language,
                    "input_char_length": len(doc_text),
                    "headings_passed": headings,
                    "overview_data": overview_data  # LLM structured JSON output
                }

                # Append record (one line per document)
                with open(debug_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(debug_record, ensure_ascii=False) + "\n")

                logger.info(f"[OVERVIEW] Debug record saved to {debug_file}")

            except Exception as e:
                logger.warning(f"[OVERVIEW] Failed to write debug file: {e}")
            # ---------------------------------------------------------

            # Convert structured JSON -> retrieval-friendly text
            doc_type = overview_data.get("doc_type", "Not clearly identifiable")
            purpose = overview_data.get("purpose", "Not clearly identifiable from the provided text")
            summary = overview_data.get("summary", "Not clearly identifiable from the provided text")
            key_topics = overview_data.get("key_topics", [])
            key_entities = overview_data.get("key_entities", [])

            if isinstance(key_topics, str):
                key_topics = [key_topics]
            if isinstance(key_entities, str):
                key_entities = [key_entities]

            parts = [
                f"DOCUMENT OVERVIEW (LLM-GENERATED) FOR: {file_name}",
                f"Document ID: {document.doc_id}",
                f"Document Type: {doc_type}",
                "",
                "=== PURPOSE / OBJECTIVE ===",
                str(purpose).strip(),
                "",
                "=== EXECUTIVE SUMMARY ===",
                str(summary).strip(),
                "",
                "=== KEY TOPICS ===",
            ]

            if key_topics:
                for i, t in enumerate(key_topics[:12], 1):
                    parts.append(f"  {i}. {str(t).strip()}")
            else:
                parts.append("  Not clearly identifiable from the provided text")

            parts.append("\n=== KEY ENTITIES ===")
            if key_entities:
                for i, ent in enumerate(key_entities[:20], 1):
                    parts.append(f"  {i}. {str(ent).strip()}")
            else:
                parts.append("  Not clearly identifiable from the provided text")

            overview_text = "\n".join(parts).strip()

            return TextChunk(
                text=overview_text,
                chunk_id=f"{document.doc_id}_OVERVIEW",
                doc_id=document.doc_id,
                start_char=0,
                end_char=len(overview_text),
                metadata={
                    **metadata,
                    "source": document.source,
                    "language": document.language,
                    "element_type": "document_overview",
                    "chunking_strategy": "overview",
                    "is_overview_chunk": True,
                    "chunk_index": -2,
                },
            )    


    def query(
        self,
        question: str,
        language: str = None,
        top_k: int = None,
        return_format: str = "text",
        conversation_history: List[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Query the RAG system.
        
        Args:
            question: User's question
            language: Response language ('en', 'ar', or None for auto-detect)
            top_k: Number of chunks to retrieve
            return_format: Format of response ('text', 'json', 'markdown')
            conversation_history: Previous conversation messages for context
            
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
        
        # Generate answer with conversation context
        answer = self.answer_generator.generate_answer(
            query=question,
            retrieved_chunks=retrieved_chunks,
            language=language,
            conversation_history=conversation_history or []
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
    
    def query_stream(
        self,
        question: str,
        language: str = None,
        top_k: int = None,
        conversation_history: List[Dict[str, str]] = None
    ):
        """
        Query the RAG system with streaming response.
        
        Args:
            question: User's question
            language: Response language ('en', 'ar', or None for auto-detect)
            top_k: Number of chunks to retrieve
            conversation_history: Previous conversation messages for context
            
        Yields:
            Tuples of (chunk_text, sources) where sources is sent only once at the beginning
        """
        logger.info(f"Processing streaming query: {question}")
        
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
        
        # Prepare sources for the client (sent once at the beginning)
        sources = []
        for idx, (chunk, score) in enumerate(retrieved_chunks, 1):
            metadata = chunk.metadata or {}
            source = {
                "id": idx,
                "text": chunk.text[:300] + "..." if len(chunk.text) > 300 else chunk.text,
                "score": float(score),
                "doc_id": chunk.doc_id,
                "source_file": metadata.get("file_name", metadata.get("source", "Unknown")),
                "page": metadata.get("page_number", metadata.get("page")),
                "chunk_index": metadata.get("chunk_index", idx - 1),
                "language": metadata.get("language", "unknown")
            }
            sources.append(source)
        
        # Generate streaming answer with conversation context
        for text_chunk in self.answer_generator.generate_answer_stream(
            query=question,
            retrieved_chunks=retrieved_chunks,
            language=language,
            conversation_history=conversation_history or []
        ):
            yield text_chunk, sources if sources else []
            sources = []  # Only send sources once
    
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
