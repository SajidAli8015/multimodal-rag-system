"""
Image extraction from Office documents (DOCX, PPTX) using python-docx and python-pptx.
Alternative to Docling's image extraction which consistently fails.
"""

import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any
from PIL import Image
import io

logger = logging.getLogger(__name__)

# Try importing Office libraries
try:
    from docx import Document as DocxDocument
    PYTHON_DOCX_AVAILABLE = True
except ImportError:
    PYTHON_DOCX_AVAILABLE = False
    logger.warning("python-docx not available. Install with: pip install python-docx")

try:
    from pptx import Presentation
    PYTHON_PPTX_AVAILABLE = True
except ImportError:
    PYTHON_PPTX_AVAILABLE = False
    logger.warning("python-pptx not available. Install with: pip install python-pptx")


def extract_images_from_docx(docx_path: str) -> List[Tuple[bytes, int, str, Dict[str, Any]]]:
    """
    Extract images from a DOCX file using python-docx.
    
    Args:
        docx_path: Path to the DOCX file
        
    Returns:
        List of tuples: (image_bytes, page_number, image_id, metadata)
        Note: DOCX doesn't have explicit page numbers, so we use section index
    """
    if not PYTHON_DOCX_AVAILABLE:
        logger.error("python-docx is not installed")
        return []
    
    path = Path(docx_path)
    extracted_images = []
    
    try:
        doc = DocxDocument(str(path))
        
        # Extract images from document relationships
        for rel_id, rel in doc.part.rels.items():
            if "image" in rel.target_ref:
                try:
                    # Get image data
                    image_part = rel.target_part
                    image_bytes = image_part.blob
                    
                    # Try to open with PIL to validate
                    try:
                        img = Image.open(io.BytesIO(image_bytes))
                        width, height = img.size
                        format_name = img.format or "unknown"
                    except Exception as e:
                        logger.warning(f"Could not open image with PIL: {e}")
                        width, height = 0, 0
                        format_name = "unknown"
                    
                    # Generate unique ID
                    image_id = f"{path.stem}_img_{rel_id}"
                    
                    # Create metadata
                    metadata = {
                        'width': width,
                        'height': height,
                        'format': format_name,
                        'size_bytes': len(image_bytes),
                        'rel_id': rel_id,
                        'source_type': 'docx'
                    }
                    
                    # Add to results (use 0 for page since DOCX doesn't have explicit pages)
                    extracted_images.append((image_bytes, 0, image_id, metadata))
                    
                except Exception as e:
                    logger.warning(f"Failed to extract image {rel_id}: {e}")
                    continue
        
        logger.info(f"Extracted {len(extracted_images)} images from {path.name}")
        
    except Exception as e:
        logger.error(f"Error processing DOCX file {path.name}: {e}")
    
    return extracted_images


def extract_images_from_pptx(pptx_path: str) -> List[Tuple[bytes, int, str, Dict[str, Any]]]:
    """
    Extract images from a PPTX file using python-pptx.
    
    Args:
        pptx_path: Path to the PPTX file
        
    Returns:
        List of tuples: (image_bytes, slide_number, image_id, metadata)
    """
    if not PYTHON_PPTX_AVAILABLE:
        logger.error("python-pptx is not installed")
        return []
    
    path = Path(pptx_path)
    extracted_images = []
    
    try:
        prs = Presentation(str(path))
        
        # Iterate through slides
        for slide_idx, slide in enumerate(prs.slides):
            slide_num = slide_idx + 1  # 1-indexed
            
            # Extract text from slide for context
            slide_text_parts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text:
                    slide_text_parts.append(shape.text)
            
            slide_text = "\n".join(slide_text_parts)
            
            # Iterate through shapes looking for images
            for shape_idx, shape in enumerate(slide.shapes):
                try:
                    # Check if shape contains an image
                    if shape.shape_type == 13:  # 13 = PICTURE
                        # Get image data
                        image = shape.image
                        image_bytes = image.blob
                        
                        # Try to open with PIL to validate and get dimensions
                        try:
                            img = Image.open(io.BytesIO(image_bytes))
                            width, height = img.size
                            format_name = img.format or "unknown"
                        except Exception as e:
                            logger.warning(f"Could not open image with PIL: {e}")
                            width, height = 0, 0
                            format_name = "unknown"
                        
                        # Generate unique ID
                        image_id = f"{path.stem}_slide{slide_num}_img{shape_idx}"
                        
                        # Create metadata with slide context
                        metadata = {
                            'width': width,
                            'height': height,
                            'format': format_name,
                            'size_bytes': len(image_bytes),
                            'slide_number': slide_num,
                            'shape_index': shape_idx,
                            'slide_text': slide_text[:500],  # First 500 chars of slide text
                            'source_type': 'pptx'
                        }
                        
                        extracted_images.append((image_bytes, slide_num, image_id, metadata))
                        
                except AttributeError:
                    # Shape doesn't have image
                    continue
                except Exception as e:
                    logger.warning(f"Failed to extract image from slide {slide_num}, shape {shape_idx}: {e}")
                    continue
        
        logger.info(f"Extracted {len(extracted_images)} images from {path.name}")
        
    except Exception as e:
        logger.error(f"Error processing PPTX file {path.name}: {e}")
    
    return extracted_images


def extract_images_office(file_path: str) -> List[Tuple[bytes, int, str, Dict[str, Any]]]:
    """
    Convenience function to extract images from Office documents.
    Automatically detects file type and uses appropriate extractor.
    
    Args:
        file_path: Path to the Office document
        
    Returns:
        List of tuples: (image_bytes, page_number, image_id, metadata)
    """
    path = Path(file_path)
    suffix = path.suffix.lower()
    
    if suffix in ['.docx', '.doc']:
        return extract_images_from_docx(str(path))
    elif suffix in ['.pptx', '.ppt']:
        return extract_images_from_pptx(str(path))
    else:
        logger.error(f"Unsupported file type: {suffix}")
        return []
