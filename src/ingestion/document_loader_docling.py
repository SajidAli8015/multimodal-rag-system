"""
Enhanced document ingestion using Docling for unified parsing.
Supports: PDF, DOCX, PPTX, HTML, CSV, Excel, Markdown with structure preservation.
"""
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from dataclasses import dataclass
from datetime import datetime
import hashlib


# Docling for unified document parsing
from docling.document_converter import DocumentConverter

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents a processed document with metadata."""
    content: str
    metadata: Dict[str, Any]
    doc_id: str
    source: str
    page_number: Optional[int] = None
    element_type: Optional[str] = None
    language: Optional[str] = None
    

class DocumentLoader:
    """Handles loading and parsing of various document types using Docling."""
    
    # All Docling supported formats
    SUPPORTED_FORMATS = {'.pdf', '.docx', '.pptx', '.html', '.csv', '.xlsx', '.md', '.asciidoc'}
    
    def __init__(self):
        """Initialize the document loader with Docling converter."""
        self.documents: List[Document] = []
        
        # Initialize Docling converter
        self.converter = DocumentConverter()
        logger.info("DocumentLoader initialized with Docling")
        
    def load_file(self, file_path: str) -> List[Document]:
        """
        Load a single file and extract its content using Docling.
        
        Args:
            file_path: Path to the file to load
            
        Returns:
            List of Document objects
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported file format: {path.suffix}")
        
        logger.info(f"Loading file: {file_path}")
        
        try:
            # Use Docling for all supported formats
            return self._load_with_docling(path)
        except Exception as e:
            logger.error(f"Error loading file {file_path}: {e}")
            raise
    
    def load_directory(self, directory_path: str, recursive: bool = True) -> List[Document]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to search subdirectories
            
        Returns:
            List of Document objects
        """
        path = Path(directory_path)
        
        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory_path}")
        
        logger.info(f"Loading documents from: {directory_path}")
        
        documents = []
        pattern = "**/*" if recursive else "*"
        
        for file_path in path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_FORMATS:
                try:
                    docs = self.load_file(str(file_path))
                    documents.extend(docs)
                    logger.info(f"Loaded {len(docs)} documents from {file_path.name}")
                except Exception as e:
                    logger.warning(f"Skipping {file_path.name}: {e}")
                    continue
        
        logger.info(f"Total documents loaded: {len(documents)}")
        return documents
    
    def _load_with_docling(self, path: Path) -> List[Document]:
        """
        Load document using Docling for unified parsing with structure preservation.
        
        Args:
            path: Path to the document
            
        Returns:
            List of Document objects
        """
        logger.info(f"Parsing {path.name} with Docling...")
        
        try:
            # Convert document
            result = self.converter.convert(str(path))
            
            # Export to markdown for clean text extraction
            markdown_content = result.document.export_to_markdown()
           
           # Hash-based doc_id from normalized markdown
            normalized_for_id = markdown_content.strip()
            doc_id = hashlib.sha256(normalized_for_id.encode("utf-8")).hexdigest()[:16]

            
            
            # Get structured dictionary for metadata
            doc_dict = result.document.export_to_dict()
            
            # Extract tables separately if available
            tables = doc_dict.get('tables', [])
            table_count = len(tables) if tables else 0
            
            # Create document
            doc = Document(
                content=markdown_content,
                metadata={
                    'file_name': path.name,
                    'original_filename': path.name,
                    'file_path': str(path),
                    'file_type': path.suffix[1:],
                    'created_at': datetime.now().isoformat(),
                    'parser': 'docling',
                    'doc_id_method': 'sha256(markdown)[:16]',
                    'table_count': table_count,
                    'has_tables': table_count > 0,
                    'content_length': len(markdown_content)
                },
                doc_id=doc_id,
                source=str(path),
                element_type='document'
            )
            
            logger.info(f"Extracted document from {path.name} ({len(markdown_content)} chars, {table_count} tables)")
            return [doc]
            
        except Exception as e:
            logger.error(f"Docling parsing failed for {path.name}: {e}")
            raise
    
    def get_supported_formats(self) -> set:
        """Return set of supported file formats."""
        return self.SUPPORTED_FORMATS


# Backward compatibility
def load_documents(file_path: str) -> List[Document]:
    """
    Convenience function to load documents.
    
    Args:
        file_path: Path to file or directory
        
    Returns:
        List of Document objects
    """
    loader = DocumentLoader()
    path = Path(file_path)
    
    if path.is_file():
        return loader.load_file(str(path))
    elif path.is_dir():
        return loader.load_directory(str(path))
    else:
        raise ValueError(f"Invalid path: {file_path}")
