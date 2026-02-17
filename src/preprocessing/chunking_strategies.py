"""
Advanced chunking strategies for different document types.
Implements multiple chunking approaches optimized for various use cases.
"""
import re
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod
from enum import Enum

logger = logging.getLogger(__name__)


class ChunkingStrategy(str, Enum):
    """Available chunking strategies."""
    FIXED_SIZE = "fixed_size"  # Current implementation
    SEMANTIC = "semantic"  # Group by semantic similarity
    STRUCTURAL = "structural"  # Respect document structure
    RECURSIVE = "recursive"  # Split hierarchically
    LEGAL = "legal"  # Specialized for legal documents


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata."""
    text: str
    chunk_id: str
    doc_id: str
    metadata: Dict[str, Any]
    start_char: int
    end_char: int
    chunk_type: Optional[str] = None  # e.g., 'heading', 'paragraph', 'section'


class BaseChunker(ABC):
    """Abstract base class for chunking strategies."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize chunker.
        
        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
    @abstractmethod
    def chunk_text(
        self, 
        text: str, 
        doc_id: str, 
        metadata: Dict[str, Any] = None
    ) -> List[TextChunk]:
        """
        Chunk text using this strategy.
        
        Args:
            text: Input text
            doc_id: Document identifier
            metadata: Additional metadata
            
        Returns:
            List of TextChunk objects
        """
        pass


class FixedSizeChunker(BaseChunker):
    """
    Fixed-size chunking with sentence boundary awareness.
    Good for: General documents, simple content
    """
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size, chunk_overlap)
        self.sentence_endings = re.compile(r'[.!?؟۔]\s+')
    
    def chunk_text(
        self, 
        text: str, 
        doc_id: str, 
        metadata: Dict[str, Any] = None
    ) -> List[TextChunk]:
        """Chunk by fixed size respecting sentence boundaries."""
        if not text:
            return []
        
        metadata = metadata or {}
        sentences = self.sentence_endings.split(text)
        
        chunks = []
        current_chunk = ""
        current_start = 0
        chunk_idx = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check if adding sentence exceeds chunk size
            if len(current_chunk) + len(sentence) > self.chunk_size and current_chunk:
                # Save current chunk
                chunk = TextChunk(
                    text=current_chunk.strip(),
                    chunk_id=f"{doc_id}_chunk_{chunk_idx}",
                    doc_id=doc_id,
                    metadata={**metadata, "chunk_index": chunk_idx},
                    start_char=current_start,
                    end_char=current_start + len(current_chunk),
                    chunk_type="paragraph"
                )
                chunks.append(chunk)
                chunk_idx += 1
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0:
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + " " + sentence
                    current_start += len(current_chunk) - self.chunk_overlap
                else:
                    current_chunk = sentence
                    current_start += len(current_chunk)
            else:
                current_chunk += " " + sentence if current_chunk else sentence
        
        # Add final chunk
        if current_chunk.strip():
            chunk = TextChunk(
                text=current_chunk.strip(),
                chunk_id=f"{doc_id}_chunk_{chunk_idx}",
                doc_id=doc_id,
                metadata={**metadata, "chunk_index": chunk_idx},
                start_char=current_start,
                end_char=current_start + len(current_chunk),
                chunk_type="paragraph"
            )
            chunks.append(chunk)
        
        logger.info(f"Fixed-size chunking: {len(chunks)} chunks created")
        return chunks


class StructuralChunker(BaseChunker):
    """
    Structure-aware chunking that respects document hierarchy.
    Good for: Structured documents, reports, manuals
    """
    
    def __init__(self, chunk_size: int = 2000, chunk_overlap: int = 200):
        super().__init__(chunk_size, chunk_overlap)
        # Markdown heading patterns
        self.heading_pattern = re.compile(r'^#{1,6}\s+(.+)$', re.MULTILINE)
        # Common section markers
        self.section_markers = re.compile(
            r'(^(Chapter|Section|Article|Part|Clause|§)\s+\d+[:\.]?\s*.+$)',
            re.MULTILINE | re.IGNORECASE
        )
    
    def chunk_text(
        self, 
        text: str, 
        doc_id: str, 
        metadata: Dict[str, Any] = None
    ) -> List[TextChunk]:
        """Chunk by document structure (sections, headings)."""
        if not text:
            return []
        
        metadata = metadata or {}
        
        # Find all headings and section markers
        sections = self._identify_sections(text)
        
        if not sections:
            # Fallback to fixed-size if no structure found
            logger.warning(f"No structure found in {doc_id}, using fixed-size chunking")
            return FixedSizeChunker(self.chunk_size, self.chunk_overlap).chunk_text(text, doc_id, metadata)
        
        chunks = []
        chunk_idx = 0
        
        for i, (section_start, section_end, section_title) in enumerate(sections):
            section_text = text[section_start:section_end].strip()
            
            # If section is larger than chunk_size, split it further
            if len(section_text) > self.chunk_size:
                # Split large sections into smaller chunks
                sub_chunks = self._split_large_section(
                    section_text, doc_id, chunk_idx, section_title, metadata
                )
                chunks.extend(sub_chunks)
                chunk_idx += len(sub_chunks)
            else:
                # Keep section as single chunk
                chunk = TextChunk(
                    text=section_text,
                    chunk_id=f"{doc_id}_chunk_{chunk_idx}",
                    doc_id=doc_id,
                    metadata={
                        **metadata, 
                        "chunk_index": chunk_idx,
                        "section_title": section_title
                    },
                    start_char=section_start,
                    end_char=section_end,
                    chunk_type="section"
                )
                chunks.append(chunk)
                chunk_idx += 1
        
        logger.info(f"Structural chunking: {len(chunks)} chunks created from {len(sections)} sections")
        return chunks
    
    def _identify_sections(self, text: str) -> List[tuple]:
        """Identify section boundaries in text."""
        sections = []
        
        # Find markdown headings
        for match in self.heading_pattern.finditer(text):
            sections.append((match.start(), match.group(1)))
        
        # Find section markers
        for match in self.section_markers.finditer(text):
            sections.append((match.start(), match.group(1)))
        
        # Sort by position
        sections.sort(key=lambda x: x[0])
        
        # Convert to (start, end, title) tuples
        section_ranges = []
        for i, (start, title) in enumerate(sections):
            end = sections[i + 1][0] if i + 1 < len(sections) else len(text)
            section_ranges.append((start, end, title))
        
        return section_ranges
    
    def _split_large_section(
        self, 
        text: str, 
        doc_id: str, 
        start_idx: int, 
        section_title: str,
        metadata: Dict[str, Any]
    ) -> List[TextChunk]:
        """Split large sections into smaller chunks."""
        chunker = FixedSizeChunker(self.chunk_size, self.chunk_overlap)
        sub_chunks = chunker.chunk_text(text, f"{doc_id}_section", metadata)
        
        # Update chunk IDs and add section title
        for i, chunk in enumerate(sub_chunks):
            chunk.doc_id = doc_id  # IMPORTANT: keep doc_id stable
            chunk.chunk_id = f"{doc_id}_chunk_{start_idx + i}"
            chunk.metadata["section_title"] = section_title
            chunk.metadata["chunk_index"] = start_idx + i
        
        return sub_chunks


class RecursiveChunker(BaseChunker):
    """
    Recursive chunking with multiple splitting strategies.
    Good for: Complex documents, mixed content types
    """
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size, chunk_overlap)
        # Separators in order of preference (try larger structures first)
        self.separators = [
            "\n\n\n",  # Multiple blank lines
            "\n\n",    # Paragraph breaks
            "\n",      # Line breaks
            ". ",      # Sentences
            "! ",
            "? ",
            "؟ ",      # Arabic question mark
            "; ",
            ": ",
            ", ",
            " ",       # Words
        ]
    
    def chunk_text(
        self, 
        text: str, 
        doc_id: str, 
        metadata: Dict[str, Any] = None
    ) -> List[TextChunk]:
        """Chunk recursively using hierarchy of separators."""
        if not text:
            return []
        
        metadata = metadata or {}
        splits = self._split_recursive(text, 0)
        
        # Convert to TextChunk objects
        chunks = []
        for i, (chunk_text, start, end) in enumerate(splits):
            chunk = TextChunk(
                text=chunk_text.strip(),
                chunk_id=f"{doc_id}_chunk_{i}",
                doc_id=doc_id,
                metadata={**metadata, "chunk_index": i},
                start_char=start,
                end_char=end,
                chunk_type="recursive"
            )
            chunks.append(chunk)
        
        logger.info(f"Recursive chunking: {len(chunks)} chunks created")
        return chunks
    
    def _split_recursive(self, text: str, offset: int) -> List[tuple]:
        """Recursively split text using hierarchy of separators."""
        # Base case: text is small enough
        if len(text) <= self.chunk_size:
            return [(text, offset, offset + len(text))]
        
        # Try each separator
        for separator in self.separators:
            if separator in text:
                parts = text.split(separator)
                
                # Rebuild chunks respecting separator
                chunks = []
                current_chunk = ""
                current_start = offset
                
                for part in parts:
                    # Try adding part to current chunk
                    test_chunk = current_chunk + separator + part if current_chunk else part
                    
                    if len(test_chunk) <= self.chunk_size:
                        current_chunk = test_chunk
                    else:
                        # Save current chunk
                        if current_chunk:
                            chunks.append((
                                current_chunk,
                                current_start,
                                current_start + len(current_chunk)
                            ))
                        
                        # Start new chunk
                        current_start += len(current_chunk) + len(separator)
                        current_chunk = part
                
                # Add final chunk
                if current_chunk:
                    chunks.append((
                        current_chunk,
                        current_start,
                        current_start + len(current_chunk)
                    ))
                
                return chunks
        
        # Fallback: force split at chunk_size
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[i:i + self.chunk_size]
            chunks.append((chunk, offset + i, offset + i + len(chunk)))
        
        return chunks


class LegalDocumentChunker(BaseChunker):
    """
    Specialized chunker for legal documents.
    Preserves articles, sections, clauses, and maintains references.
    Good for: Contracts, legal documents, regulations
    """
    
    def __init__(self, chunk_size: int = 2000, chunk_overlap: int = 300):
        super().__init__(chunk_size, chunk_overlap)
        
        # Legal document structure patterns
        self.article_pattern = re.compile(
            r'(^|\n)(Article|Art\.|Section|§|Clause)\s+(\d+[\.\:]?\d*)\s*[:\-]?\s*(.+?)(?=\n(Article|Art\.|Section|§|Clause)|\Z)',
            re.IGNORECASE | re.DOTALL
        )
        
        # Subsection patterns
        self.subsection_pattern = re.compile(
            r'^\s*\(([a-z0-9]+)\)\s*(.+?)(?=\n\s*\([a-z0-9]+\)|\Z)',
            re.MULTILINE | re.DOTALL
        )
        
        # Reference patterns to preserve
        self.reference_pattern = re.compile(
            r'(Article|Section|Clause|§)\s+\d+[\.\:]?\d*',
            re.IGNORECASE
        )
    
    def chunk_text(
        self, 
        text: str, 
        doc_id: str, 
        metadata: Dict[str, Any] = None
    ) -> List[TextChunk]:
        """Chunk legal document preserving structure."""
        if not text:
            return []
        
        metadata = metadata or {}
        
        # Find all articles/sections
        articles = list(self.article_pattern.finditer(text))
        
        if not articles:
            # No legal structure found, fallback to structural
            logger.warning(f"No legal structure found in {doc_id}, using structural chunking")
            return StructuralChunker(self.chunk_size, self.chunk_overlap).chunk_text(text, doc_id, metadata)
        
        chunks = []
        chunk_idx = 0
        
        for i, match in enumerate(articles):
            article_type = match.group(2)  # Article, Section, etc.
            article_num = match.group(3)   # Number
            article_text = match.group(4).strip()
            
            # Extract cross-references
            references = self.reference_pattern.findall(article_text)
            
            # If article is large, split into subsections
            if len(article_text) > self.chunk_size:
                subsections = list(self.subsection_pattern.finditer(article_text))
                
                if subsections:
                    # Split by subsections
                    for sub in subsections:
                        sub_id = sub.group(1)
                        sub_text = sub.group(2).strip()
                        
                        chunk = TextChunk(
                            text=f"{article_type} {article_num}({sub_id}): {sub_text}",
                            chunk_id=f"{doc_id}_chunk_{chunk_idx}",
                            doc_id=doc_id,
                            metadata={
                                **metadata,
                                "chunk_index": chunk_idx,
                                "article_type": article_type,
                                "article_number": article_num,
                                "subsection": sub_id,
                                "references": references
                            },
                            start_char=match.start(),
                            end_char=match.end(),
                            chunk_type="legal_subsection"
                        )
                        chunks.append(chunk)
                        chunk_idx += 1
                else:
                    # No subsections, split by sentences
                    sub_chunks = self._split_long_article(
                        article_text, doc_id, chunk_idx, 
                        f"{article_type} {article_num}", references, metadata
                    )
                    chunks.extend(sub_chunks)
                    chunk_idx += len(sub_chunks)
            else:
                # Keep article as single chunk
                chunk = TextChunk(
                    text=f"{article_type} {article_num}: {article_text}",
                    chunk_id=f"{doc_id}_chunk_{chunk_idx}",
                    doc_id=doc_id,
                    metadata={
                        **metadata,
                        "chunk_index": chunk_idx,
                        "article_type": article_type,
                        "article_number": article_num,
                        "references": references
                    },
                    start_char=match.start(),
                    end_char=match.end(),
                    chunk_type="legal_article"
                )
                chunks.append(chunk)
                chunk_idx += 1
        
        logger.info(f"Legal chunking: {len(chunks)} chunks created from {len(articles)} articles")
        return chunks
    
    def _split_long_article(
        self, 
        text: str, 
        doc_id: str, 
        start_idx: int,
        article_title: str,
        references: List[str],
        metadata: Dict[str, Any]
    ) -> List[TextChunk]:
        """Split long articles into smaller chunks."""
        chunker = FixedSizeChunker(self.chunk_size, self.chunk_overlap)
        sub_chunks = chunker.chunk_text(text, f"{doc_id}_article", metadata)
        
        # Update with article context
        for i, chunk in enumerate(sub_chunks):
            chunk.doc_id = doc_id  # IMPORTANT: keep doc_id stable
            chunk.chunk_id = f"{doc_id}_chunk_{start_idx + i}"
            chunk.metadata.update({
                "chunk_index": start_idx + i,
                "article_title": article_title,
                "references": references
            })
            chunk.chunk_type = "legal_article_part"
        
        return sub_chunks


class ChunkerFactory:
    """Factory for creating chunking strategies."""
    
    @staticmethod
    def create(
        strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> BaseChunker:
        """
        Create a chunker instance.
        
        Args:
            strategy: Chunking strategy to use
            chunk_size: Target chunk size
            chunk_overlap: Overlap between chunks
            
        Returns:
            Chunker instance
        """
        if strategy == ChunkingStrategy.FIXED_SIZE:
            return FixedSizeChunker(chunk_size, chunk_overlap)
        elif strategy == ChunkingStrategy.STRUCTURAL:
            return StructuralChunker(chunk_size, chunk_overlap)
        elif strategy == ChunkingStrategy.RECURSIVE:
            return RecursiveChunker(chunk_size, chunk_overlap)
        elif strategy == ChunkingStrategy.LEGAL:
            return LegalDocumentChunker(chunk_size, chunk_overlap)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
