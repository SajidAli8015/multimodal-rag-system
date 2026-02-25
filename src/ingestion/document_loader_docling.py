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

# Image processing
from src.ingestion.image_processor import ImageProcessor, ImageContent
from src.ingestion.pymupdf_extractor import extract_images_pymupdf, PYMUPDF_AVAILABLE
from src.ingestion.office_extractor import extract_images_office, PYTHON_DOCX_AVAILABLE, PYTHON_PPTX_AVAILABLE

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
    SUPPORTED_FORMATS = {'.pdf', '.docx', '.doc', '.pptx', '.html', '.csv', '.xlsx', '.md', '.txt', '.asciidoc'}
    
    def __init__(self, process_images: bool = True, gemini_api_key: Optional[str] = None):
        """Initialize the document loader with Docling converter.
        
        Args:
            process_images: Whether to process images with Gemini Vision
            gemini_api_key: Google API key for Gemini Vision (optional)
        """
        self.documents: List[Document] = []
        self.process_images = process_images
        
        # Initialize Docling converter
        self.converter = DocumentConverter()
        
        # Initialize image processor if enabled
        self.image_processor = None
        if process_images:
            try:
                self.image_processor = ImageProcessor(api_key=gemini_api_key)
                logger.info("DocumentLoader initialized with Docling and ImageProcessor")
            except Exception as e:
                logger.warning(f"Failed to initialize ImageProcessor: {e}. Image processing disabled.")
                self.process_images = False
        else:
            logger.info("DocumentLoader initialized with Docling (image processing disabled)")
        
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
            # Handle plain text files directly (Docling doesn't support .txt)
            if path.suffix.lower() == '.txt':
                return self._load_text_file(path)
            
            # Handle old .doc format by converting to .docx first
            if path.suffix.lower() == '.doc':
                return self._load_doc_file(path)
            
            # Use Docling for all other supported formats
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
            
            # Extract structural information
            pages = doc_dict.get('pages', [])
            page_count = len(pages) if pages else 1
            
            # Count structural elements
            elements = doc_dict.get('body', [])
            element_types = {}
            section_count = 0
            heading_count = 0
            figure_count = 0
            list_count = 0
            reference_count = 0
            citation_count = 0
            paragraph_count = 0
            
            for element in elements:
                # Skip if element is not a dict
                if not isinstance(element, dict):
                    continue
                    
                elem_type = element.get('type', 'unknown')
                element_types[elem_type] = element_types.get(elem_type, 0) + 1
                
                if elem_type == 'section':
                    section_count += 1
                elif elem_type in ['heading', 'title']:
                    heading_count += 1
                elif elem_type in ['figure', 'image']:
                    figure_count += 1
                elif elem_type in ['list', 'list-item']:
                    list_count += 1
                elif elem_type == 'reference':
                    reference_count += 1
                elif elem_type == 'paragraph':
                    paragraph_count += 1
            
            # Extract references section if available
            references = doc_dict.get('references', [])
            if references:
                reference_count = len(references)
            
            # Count citations in text (looking for [1], [2], etc. patterns)
            import re
            citation_pattern = r'\[\d+\]'
            citations_found = re.findall(citation_pattern, markdown_content)
            citation_count = len(set(citations_found))  # Unique citations
            
            # Extract main sections/chapters if available
            main_sections = []
            for element in elements:
                # Skip if element is not a dict
                if not isinstance(element, dict):
                    continue
                    
                if element.get('type') in ['heading', 'title']:
                    text = element.get('text', '').strip()
                    if text and len(text) < 100:  # Reasonable heading length
                        main_sections.append(text)
            
            # Word count estimate
            word_count = len(markdown_content.split())
            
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
                    'content_length': len(markdown_content),
                    'page_count': page_count,
                    'section_count': section_count,
                    'heading_count': heading_count,
                    'figure_count': figure_count,
                    'list_count': list_count,
                    'reference_count': reference_count,
                    'citation_count': citation_count,
                    'paragraph_count': paragraph_count,
                    'word_count': word_count,
                    'main_sections': main_sections[:10],  # First 10 main sections
                    'element_types': element_types
                },
                doc_id=doc_id,
                source=str(path),
                element_type='document'
            )
            
            logger.info(f"Extracted document from {path.name} ({len(markdown_content)} chars, {page_count} pages, {section_count} sections, {table_count} tables, {citation_count} citations, {figure_count} figures)")
            
            documents = [doc]
            
            # Store parent doc_id for images to share
            parent_doc_id = doc_id
            
            # Process images if enabled
            # Note: Docling's image extraction consistently fails (returns None) for most documents
            # We use specialized extractors instead: PyMuPDF for PDFs, python-docx/pptx for Office
            image_contents = []
            if self.process_images and self.image_processor:
                # For PDFs, use PyMuPDF
                if PYMUPDF_AVAILABLE and path.suffix.lower() == '.pdf':
                    logger.info(f"Extracting images from {path.name} using PyMuPDF...")
                    try:
                        pymupdf_images = extract_images_pymupdf(str(path))
                        
                        if pymupdf_images:
                            logger.info(f"PyMuPDF found {len(pymupdf_images)} extractable images")
                            
                            # Process each PyMuPDF image
                            for image_bytes, page_num, image_id, metadata in pymupdf_images:
                                try:
                                    # Extract page text context from metadata
                                    page_text = metadata.get('page_text', '')
                                    
                                    img_content = self.image_processor.process_image(
                                        image_data=image_bytes,
                                        source_file=path.name,
                                        page_number=page_num,
                                        caption=None,
                                        page_context=page_text
                                    )
                                    image_contents.append(img_content)
                                except Exception as e:
                                    logger.warning(f"Failed to process PyMuPDF image {image_id}: {e}")
                                    continue
                            
                            logger.info(f"Successfully processed {len(image_contents)} images using PyMuPDF")
                        else:
                            logger.info(f"No images found in {path.name}")
                    except Exception as e:
                        logger.warning(f"PyMuPDF image extraction failed: {e}")
                
                # For Office documents (DOCX, PPTX), use python-docx/pptx
                elif path.suffix.lower() in ['.docx', '.doc', '.pptx', '.ppt']:
                    extractor_available = (
                        (path.suffix.lower() in ['.docx', '.doc'] and PYTHON_DOCX_AVAILABLE) or
                        (path.suffix.lower() in ['.pptx', '.ppt'] and PYTHON_PPTX_AVAILABLE)
                    )
                    
                    if extractor_available:
                        logger.info(f"Extracting images from {path.name} using Office extractors...")
                        try:
                            office_images = extract_images_office(str(path))
                            
                            if office_images:
                                logger.info(f"Office extractor found {len(office_images)} extractable images")
                                
                                # Process each Office image
                                for image_bytes, page_num, image_id, metadata in office_images:
                                    try:
                                        # Extract context from metadata (slide text for PPTX)
                                        context_text = metadata.get('slide_text', '')
                                        
                                        img_content = self.image_processor.process_image(
                                            image_data=image_bytes,
                                            source_file=path.name,
                                            page_number=page_num,
                                            caption=None,
                                            page_context=context_text
                                        )
                                        image_contents.append(img_content)
                                    except Exception as e:
                                        logger.warning(f"Failed to process Office image {image_id}: {e}")
                                        continue
                                
                                logger.info(f"Successfully processed {len(image_contents)} images from Office document")
                            else:
                                logger.info(f"No images found in {path.name}")
                        except Exception as e:
                            logger.warning(f"Office image extraction failed: {e}")
                    else:
                        logger.warning(f"Office extractor not available for {path.suffix}. Install python-docx and/or python-pptx")
                
                # Create document chunks for each processed image
                if image_contents:
                    for img_content in image_contents:
                        # Combine OCR text and description
                        combined_content = f"[IMAGE: {img_content.image_type.upper()}]\n\n"
                        
                        if img_content.caption:
                            combined_content += f"Caption: {img_content.caption}\n\n"
                        
                        if img_content.ocr_text:
                            combined_content += f"Text extracted from image:\n{img_content.ocr_text}\n\n"
                        
                        combined_content += f"Visual description:\n{img_content.description}"
                        
                        # Use parent doc_id so images are part of the same document
                        # Generate unique chunk_id for this specific image chunk
                        chunk_id = hashlib.sha256(combined_content.encode()).hexdigest()[:16]
                        
                        img_doc = Document(
                            content=combined_content,
                            metadata={
                                'file_name': path.name,
                                'original_filename': path.name,
                                'file_path': str(path),
                                'file_type': 'image',
                                'image_id': img_content.image_id,
                                'image_type': img_content.image_type,
                                'page_number': img_content.page_number,
                                'caption': img_content.caption,
                                'has_ocr_text': bool(img_content.ocr_text),
                                'ocr_text_length': len(img_content.ocr_text) if img_content.ocr_text else 0,
                                'description_length': len(img_content.description),
                                'created_at': datetime.now().isoformat(),
                                'parser': 'pymupdf+gemini_vision',
                                'image_width': img_content.metadata.get('width'),
                                'image_height': img_content.metadata.get('height'),
                                'chunk_id': chunk_id,  # Unique ID for this chunk
                            },
                            doc_id=parent_doc_id,  # Share parent document's ID
                            source=str(path),
                            page_number=img_content.page_number,
                            element_type='image'
                        )
                        
                        documents.append(img_doc)
                    
                    logger.info(f"Created {len(image_contents)} image documents from {path.name}")
            
            return documents
            
        except Exception as e:
            logger.error(f"Docling parsing failed for {path.name}: {e}")
            raise
    
    def _load_text_file(self, path: Path) -> List[Document]:
        """
        Load a plain text file directly with automatic encoding detection.
        
        Args:
            path: Path to the .txt file
            
        Returns:
            List containing a single Document object
        """
        logger.info(f"Loading plain text file: {path.name}")
        
        try:
            # Try multiple encodings in order of likelihood
            encodings = ['utf-8', 'utf-16', 'utf-16le', 'utf-16be', 'cp1256', 'iso-8859-6', 'latin-1']
            content = None
            detected_encoding = None
            
            for encoding in encodings:
                try:
                    with open(path, 'r', encoding=encoding) as f:
                        content = f.read()
                    detected_encoding = encoding
                    logger.info(f"Successfully decoded {path.name} with {encoding}")
                    break
                except (UnicodeDecodeError, UnicodeError):
                    continue
            
            if content is None:
                raise ValueError(f"Could not decode {path.name} with any supported encoding")
            
            if not content.strip():
                raise ValueError(f"Empty text file: {path.name}")
            
            # Count basic statistics
            lines = content.split('\n')
            word_count = len(content.split())
            char_count = len(content)
            
            # Create document
            doc = Document(
                content=content,
                metadata={
                    'file_name': path.name,
                    'file_path': str(path),
                    'file_type': 'text',
                    'file_size': path.stat().st_size,
                    'last_modified': datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
                    'line_count': len(lines),
                    'word_count': word_count,
                    'char_count': char_count,
                    'encoding': detected_encoding
                },
                doc_id=path.stem,
                source=str(path),
                element_type='text'
            )
            
            logger.info(f"Loaded text file: {path.name} ({word_count} words, {len(lines)} lines, encoding: {detected_encoding})")
            return [doc]
            
        except Exception as e:
            logger.error(f"Failed to load text file {path.name}: {e}")
            raise
    
    def _load_doc_file(self, path: Path) -> List[Document]:
        """
        Load a .doc file by converting it to .docx first.
        
        Args:
            path: Path to the .doc file
            
        Returns:
            List of Document objects
        """
        logger.info(f"Loading .doc file: {path.name}")
        
        try:
            import subprocess
            import tempfile
            
            # Create temporary .docx file
            with tempfile.NamedTemporaryFile(suffix='.docx', delete=False) as tmp:
                tmp_docx_path = tmp.name
            
            try:
                # Try using LibreOffice to convert .doc to .docx
                logger.info(f"Converting {path.name} to .docx format...")
                result = subprocess.run(
                    ['soffice', '--headless', '--convert-to', 'docx', '--outdir', 
                     os.path.dirname(tmp_docx_path), str(path)],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                
                if result.returncode != 0:
                    raise RuntimeError(f"LibreOffice conversion failed: {result.stderr}")
                
                # The converted file will be in the same directory with .docx extension
                converted_path = Path(os.path.dirname(tmp_docx_path)) / f"{path.stem}.docx"
                
                if not converted_path.exists():
                    raise FileNotFoundError(f"Converted file not found: {converted_path}")
                
                # Load the converted .docx file with Docling
                docs = self._load_with_docling(converted_path)
                
                # Update metadata to reflect original .doc source
                for doc in docs:
                    doc.metadata['original_format'] = 'doc'
                    doc.metadata['file_name'] = path.name
                    doc.metadata['file_path'] = str(path)
                    doc.source = str(path)
                
                logger.info(f"Successfully converted and loaded {path.name}")
                return docs
                
            finally:
                # Clean up temporary files
                if os.path.exists(tmp_docx_path):
                    os.unlink(tmp_docx_path)
                converted_path = Path(os.path.dirname(tmp_docx_path)) / f"{path.stem}.docx"
                if converted_path.exists():
                    os.unlink(converted_path)
                    
        except subprocess.TimeoutExpired:
            logger.error(f"Conversion timeout for {path.name}")
            raise RuntimeError(f"Document conversion timed out. Please convert {path.name} to .docx manually.")
        except FileNotFoundError as e:
            if 'soffice' in str(e):
                logger.error("LibreOffice not found - required for .doc file conversion")
                raise RuntimeError(
                    "LibreOffice is required to process .doc files. Please install it:\n"
                    "  macOS: brew install --cask libreoffice\n"
                    "  Ubuntu: sudo apt-get install libreoffice\n"
                    "Or convert the file to .docx format manually."
                )
            raise
        except Exception as e:
            logger.error(f"Failed to load .doc file {path.name}: {e}")
            raise RuntimeError(
                f"Failed to process .doc file. Please convert {path.name} to .docx format. Error: {e}"
            )
    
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
