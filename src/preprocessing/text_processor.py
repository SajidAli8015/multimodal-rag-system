"""
Text preprocessing module for multilingual content.
Handles normalization, cleaning, and chunking for English and Arabic text.
"""
import re
import logging
from typing import List, Dict, Any
from dataclasses import dataclass

# Arabic text processing
import arabic_reshaper
from bidi.algorithm import get_display

from config import settings

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata."""
    text: str
    chunk_id: str
    doc_id: str
    metadata: Dict[str, Any]
    start_char: int
    end_char: int


class ArabicNormalizer:
    """Handles Arabic-specific text normalization."""
    
    # MINIMAL normalization for multilingual embeddings
    # Do NOT normalize character forms as it breaks semantic matching with E5 models
    
    # Diacritics (Tashkeel) to remove - these are safe to remove
    ARABIC_DIACRITICS = re.compile(r'[\u064B-\u065F\u0670]')
    
    @staticmethod
    def normalize(text: str, remove_diacritics: bool = True) -> str:
        """
        Normalize Arabic text with MINIMAL changes for embedding models.
        
        Important: For multilingual embedding models (like E5), we should NOT
        normalize character forms (أ→ا, ى→ي, etc.) as it breaks semantic matching.
        The model is trained on original Arabic text and handles variations.
        
        Args:
            text: Input Arabic text
            remove_diacritics: Whether to remove diacritical marks (harakat)
            
        Returns:
            Normalized text
        """
        # Only remove diacritics (harakat) - they don't affect meaning significantly
        if remove_diacritics:
            text = ArabicNormalizer.ARABIC_DIACRITICS.sub('', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    @staticmethod
    def reshape_for_display(text: str) -> str:
        """
        Reshape Arabic text for proper display (RTL).
        
        Args:
            text: Arabic text
            
        Returns:
            Reshaped text for display
        """
        reshaped_text = arabic_reshaper.reshape(text)
        bidi_text = get_display(reshaped_text)
        return bidi_text


class TextNormalizer:
    """General text normalizer for multilingual content."""
    
    def __init__(self):
        """Initialize the text normalizer."""
        self.arabic_normalizer = ArabicNormalizer()
    
    def normalize(self, text: str, language: str = None) -> str:
        """
        Normalize text based on language.
        
        Args:
            text: Input text
            language: Language code ('en', 'ar', or None for auto-detect)
            
        Returns:
            Normalized text
        """
        if not text:
            return ""
        
        # Detect language if not provided
        if language is None:
            language = self._detect_language(text)
        
        # Remove excessive whitespace
        text = self._clean_whitespace(text)
        
        # Apply language-specific normalization
        if language == 'ar':
            text = self.arabic_normalizer.normalize(text)
        elif language == 'en':
            text = self._normalize_english(text)
        
        return text
    
    @staticmethod
    def _clean_whitespace(text: str) -> str:
        """Remove excessive whitespace while preserving structure."""
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        # Replace multiple newlines with double newline
        text = re.sub(r'\n\n+', '\n\n', text)
        # Strip leading/trailing whitespace
        text = text.strip()
        return text
    
    @staticmethod
    def _normalize_english(text: str) -> str:
        """Normalize English text."""
        # Convert to lowercase for embedding (optional)
        # text = text.lower()
        
        # Remove special characters (keep punctuation)
        # text = re.sub(r'[^\w\s\.,!?;:\-\(\)]', '', text)
        
        return text
    
    @staticmethod
    def _detect_language(text: str) -> str:
        """Detect if text is primarily Arabic or English."""
        arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
        total_chars = len([c for c in text if c.isalpha()])
        
        if total_chars == 0:
            return "en"
        
        arabic_ratio = arabic_chars / total_chars
        return "ar" if arabic_ratio > 0.3 else "en"


class TextChunker:
    """Handles intelligent text chunking for RAG."""
    
    def __init__(
        self, 
        chunk_size: int = None, 
        chunk_overlap: int = None,
        respect_sentence_boundaries: bool = True
    ):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Maximum chunk size in characters
            chunk_overlap: Number of overlapping characters between chunks
            respect_sentence_boundaries: Try to split at sentence boundaries
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.respect_sentence_boundaries = respect_sentence_boundaries
        
        # Sentence boundary markers for English and Arabic
        self.sentence_endings = re.compile(r'[.!?؟۔]\s+')
    
    def chunk_text(
        self, 
        text: str, 
        doc_id: str, 
        metadata: Dict[str, Any] = None
    ) -> List[TextChunk]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Input text to chunk
            doc_id: Document identifier
            metadata: Additional metadata to attach to chunks
            
        Returns:
            List of TextChunk objects
        """
        if not text:
            return []
        
        metadata = metadata or {}
        chunks = []
        
        if self.respect_sentence_boundaries:
            chunks = self._chunk_by_sentences(text, doc_id, metadata)
        else:
            chunks = self._chunk_by_size(text, doc_id, metadata)
        
        return chunks
    
    def _chunk_by_sentences(
        self, 
        text: str, 
        doc_id: str, 
        metadata: Dict[str, Any]
    ) -> List[TextChunk]:
        """Chunk text respecting sentence boundaries."""
        # Split into sentences
        sentences = self.sentence_endings.split(text)
        
        chunks = []
        current_chunk = ""
        current_start = 0
        chunk_idx = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check if adding this sentence exceeds chunk size
            if len(current_chunk) + len(sentence) > self.chunk_size and current_chunk:
                # Save current chunk
                chunk = TextChunk(
                    text=current_chunk.strip(),
                    chunk_id=f"{doc_id}_chunk_{chunk_idx}",
                    doc_id=doc_id,
                    metadata={**metadata, "chunk_index": chunk_idx},
                    start_char=current_start,
                    end_char=current_start + len(current_chunk)
                )
                chunks.append(chunk)
                chunk_idx += 1
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0:
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + " " + sentence
                    current_start = current_start + len(current_chunk) - self.chunk_overlap
                else:
                    current_chunk = sentence
                    current_start = current_start + len(current_chunk)
            else:
                # Add sentence to current chunk
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
        
        # Add the last chunk
        if current_chunk.strip():
            chunk = TextChunk(
                text=current_chunk.strip(),
                chunk_id=f"{doc_id}_chunk_{chunk_idx}",
                doc_id=doc_id,
                metadata={**metadata, "chunk_index": chunk_idx},
                start_char=current_start,
                end_char=current_start + len(current_chunk)
            )
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_by_size(
        self, 
        text: str, 
        doc_id: str, 
        metadata: Dict[str, Any]
    ) -> List[TextChunk]:
        """Simple chunking by character count."""
        chunks = []
        start = 0
        chunk_idx = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            
            chunk = TextChunk(
                text=chunk_text,
                chunk_id=f"{doc_id}_chunk_{chunk_idx}",
                doc_id=doc_id,
                metadata={**metadata, "chunk_index": chunk_idx},
                start_char=start,
                end_char=end
            )
            chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            chunk_idx += 1
        
        return chunks


class TableProcessor:
    """Specialized processor for table content."""
    
    @staticmethod
    def process_table(
        table_text: str,
        doc_id: str,
        metadata: Dict[str, Any] = None
    ) -> List[TextChunk]:
        """
        Process table content into searchable chunks.
        
        Args:
            table_text: Table in text format
            doc_id: Document identifier
            metadata: Additional metadata
            
        Returns:
            List of TextChunk objects
        """
        metadata = metadata or {}
        chunks = []
        
        # Split table into rows
        rows = table_text.split('\n')
        
        # Create chunks for the entire table
        full_table_chunk = TextChunk(
            text=table_text,
            chunk_id=f"{doc_id}_table_full",
            doc_id=doc_id,
            metadata={**metadata, "chunk_type": "table_full"},
            start_char=0,
            end_char=len(table_text)
        )
        chunks.append(full_table_chunk)
        
        # Optionally create chunks for individual rows for better retrieval
        for idx, row in enumerate(rows[1:], 1):  # Skip header
            if row.strip():
                row_chunk = TextChunk(
                    text=f"{rows[0]}\n{row}",  # Include header with each row
                    chunk_id=f"{doc_id}_table_row_{idx}",
                    doc_id=doc_id,
                    metadata={
                        **metadata, 
                        "chunk_type": "table_row",
                        "row_index": idx
                    },
                    start_char=0,
                    end_char=len(row)
                )
                chunks.append(row_chunk)
        
        return chunks
