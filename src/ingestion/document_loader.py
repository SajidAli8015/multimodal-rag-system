"""
Document ingestion module for loading and parsing various document types.
Supports: PDF, DOCX, TXT, CSV, Excel files with multilingual content.
"""
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from dataclasses import dataclass
from datetime import datetime

# Document parsing
import pypdf
from docx import Document as DocxDocument
import pandas as pd
from unstructured.partition.auto import partition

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
    """Handles loading and parsing of various document types."""
    
    SUPPORTED_FORMATS = {'.pdf', '.docx', '.txt', '.csv', '.xlsx', '.xls'}
    
    def __init__(self):
        """Initialize the document loader."""
        self.documents: List[Document] = []
        
    def load_file(self, file_path: str) -> List[Document]:
        """
        Load a single file and extract its content.
        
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
            if path.suffix.lower() == '.pdf':
                return self._load_pdf(path)
            elif path.suffix.lower() == '.docx':
                return self._load_docx(path)
            elif path.suffix.lower() == '.txt':
                return self._load_text(path)
            elif path.suffix.lower() in {'.csv', '.xlsx', '.xls'}:
                return self._load_table(path)
            else:
                return self._load_generic(path)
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
    
    def _load_pdf(self, path: Path) -> List[Document]:
        """Load and parse PDF documents."""
        documents = []
        
        with open(path, 'rb') as file:
            pdf_reader = pypdf.PdfReader(file)
            
            for page_num, page in enumerate(pdf_reader.pages, start=1):
                text = page.extract_text()
                if text.strip():
                    doc = Document(
                        content=text,
                        metadata={
                            'file_name': path.name,
                            'file_path': str(path),
                            'file_type': 'pdf',
                            'created_at': datetime.now().isoformat()
                        },
                        doc_id=f"{path.stem}_page_{page_num}",
                        source=str(path),
                        page_number=page_num,
                        element_type='text'
                    )
                    documents.append(doc)
        
        return documents
    
    def _load_docx(self, path: Path) -> List[Document]:
        """Load and parse DOCX documents."""
        doc = DocxDocument(path)
        
        # Extract all paragraphs
        text_content = []
        for para in doc.paragraphs:
            if para.text.strip():
                text_content.append(para.text)
        
        # Extract table content
        for table in doc.tables:
            table_text = []
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells]
                table_text.append(' | '.join(row_text))
            text_content.append('\nTable:\n' + '\n'.join(table_text))
        
        full_text = '\n'.join(text_content)
        
        return [Document(
            content=full_text,
            metadata={
                'file_name': path.name,
                'file_path': str(path),
                'file_type': 'docx',
                'created_at': datetime.now().isoformat()
            },
            doc_id=path.stem,
            source=str(path),
            element_type='document'
        )]
    
    def _load_text(self, path: Path) -> List[Document]:

        """Load plain text files."""
        with open(path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        return [Document(
            content=content,
            metadata={
                'file_name': path.name,
                'file_path': str(path),
                'file_type': 'txt',
                'created_at': datetime.now().isoformat()
            },
            doc_id=path.stem,
            source=str(path),
            element_type='text'
        )]
    
    def _load_table(self, path: Path) -> List[Document]:
        """Load tabular data (CSV, Excel)."""
        try:
            # Read the table
            if path.suffix.lower() == '.csv':
                df = pd.read_csv(path, encoding='utf-8')
            else:
                df = pd.read_excel(path)
            
            # Convert to text representation
            documents = []
            
            # Create a document for the entire table
            table_text = f"Table: {path.name}\n\n"
            table_text += df.to_string(index=False)
            
            doc = Document(
                content=table_text,
                metadata={
                    "num_rows": len(df),
                    "num_columns": len(df.columns),
                    "columns": list(df.columns),
                    "created_at": datetime.now().isoformat()
                },
                doc_id=f"{path.stem}_table",
                source=str(path),
                element_type="table"
            )
            documents.append(doc)
            
            # Optionally, create documents for each row
            # This helps with granular retrieval
            for idx, row in df.iterrows():
                row_text = "\n".join([f"{col}: {val}" for col, val in row.items()])
                
                row_doc = Document(
                    content=row_text,
                    metadata={
                        "row_number": idx,
                        "table_name": path.name,
                        "created_at": datetime.now().isoformat()
                    },
                    doc_id=f"{path.stem}_row_{idx}",
                    source=str(path),
                    element_type="table_row"
                )
                documents.append(row_doc)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error loading table {path}: {e}")
            raise
    
    def _load_generic(self, path: Path) -> List[Document]:
        """Load using the generic auto-partitioner."""
        elements = partition(filename=str(path))
        return self._elements_to_documents(elements, path)
    
    def _elements_to_documents(
        self, 
        elements: List[Any], 
        source_path: Path
    ) -> List[Document]:
        """Convert unstructured elements to Document objects."""
        documents = []
        
        for idx, element in enumerate(elements):
            # Extract text content
            text = str(element)
            
            # Skip empty elements
            if not text.strip():
                continue
            
            # Build metadata
            metadata = {
                "created_at": datetime.now().isoformat(),
                "file_name": source_path.name,
                "file_type": source_path.suffix
            }
            
            # Add element-specific metadata if available
            if hasattr(element, 'metadata'):
                elem_meta = element.metadata.to_dict()
                metadata.update(elem_meta)
            
            # Detect language (basic heuristic)
            language = self._detect_language(text)
            
            doc = Document(
                content=text,
                metadata=metadata,
                doc_id=f"{source_path.stem}_{idx}",
                source=str(source_path),
                page_number=metadata.get('page_number'),
                element_type=element.category if hasattr(element, 'category') else None,
                language=language
            )
            
            documents.append(doc)
        
        return documents
    
    @staticmethod
    def _detect_language(text: str) -> str:
        """
        Simple language detection (English vs Arabic).
        For production, consider using langdetect or similar.
        """
        # Count Arabic characters
        arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
        total_chars = len([c for c in text if c.isalpha()])
        
        if total_chars == 0:
            return "unknown"
        
        arabic_ratio = arabic_chars / total_chars
        
        if arabic_ratio > 0.3:
            return "ar"
        else:
            return "en"
