"""
Alternative image extraction using PyMuPDF as fallback when Docling fails.
"""

import logging
from pathlib import Path
from typing import List, Tuple
from PIL import Image
import io

logger = logging.getLogger(__name__)

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    logger.warning("PyMuPDF not available. Install with: pip install pymupdf")


class PyMuPDFImageExtractor:
    """Extract images from PDF using PyMuPDF as alternative to Docling."""
    
    def __init__(self):
        """Initialize the extractor."""
        if not PYMUPDF_AVAILABLE:
            raise ImportError("PyMuPDF is required but not installed")
    
    def extract_images(self, pdf_path: str) -> List[Tuple[Image.Image, int, str]]:
        """
        Extract all images from a PDF file.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of tuples: (PIL Image, page_number, image_id)
        """
        images = []
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images(full=True)
                
                logger.info(f"Page {page_num + 1}: Found {len(image_list)} images")
                
                for img_index, img_info in enumerate(image_list):
                    try:
                        xref = img_info[0]  # XREF number
                        
                        # Extract image
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        
                        # Convert to PIL Image
                        pil_image = Image.open(io.BytesIO(image_bytes))
                        
                        # Generate image ID
                        image_id = f"page{page_num + 1}_img{img_index + 1}"
                        
                        images.append((pil_image, page_num + 1, image_id))
                        
                        logger.info(f"Extracted image: {image_id}, size: {pil_image.size}, mode: {pil_image.mode}")
                        
                    except Exception as e:
                        logger.warning(f"Failed to extract image {img_index} from page {page_num + 1}: {e}")
                        continue
            
            doc.close()
            logger.info(f"Total images extracted: {len(images)}")
            
        except Exception as e:
            logger.error(f"Failed to extract images from {pdf_path}: {e}")
        
        return images
    
    def extract_images_as_bytes(self, pdf_path: str) -> List[Tuple[bytes, int, str, dict]]:
        """
        Extract images as bytes with metadata and surrounding text context.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of tuples: (image_bytes, page_number, image_id, metadata)
            metadata includes 'page_text' with surrounding context
        """
        images = []
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images(full=True)
                
                # Extract page text for context
                page_text = page.get_text()
                
                for img_index, img_info in enumerate(image_list):
                    try:
                        xref = img_info[0]
                        
                        # Extract image
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        
                        # Get metadata including page text context
                        metadata = {
                            "width": base_image.get("width"),
                            "height": base_image.get("height"),
                            "colorspace": base_image.get("colorspace"),
                            "bpc": base_image.get("bpc"),  # bits per component
                            "ext": base_image.get("ext"),  # extension
                            "xref": xref,
                            "page_text": page_text  # Include full page text for context
                        }
                        
                        image_id = f"page{page_num + 1}_img{img_index + 1}"
                        
                        images.append((image_bytes, page_num + 1, image_id, metadata))
                        
                    except Exception as e:
                        logger.warning(f"Failed to extract image {img_index} from page {page_num + 1}: {e}")
                        continue
            
            doc.close()
            
        except Exception as e:
            logger.error(f"Failed to extract images from {pdf_path}: {e}")
        
        return images


def extract_images_pymupdf(pdf_path: str) -> List[Tuple[bytes, int, str, dict]]:
    """
    Convenience function to extract images using PyMuPDF.
    
    Args:
        pdf_path: Path to PDF file
        
    Returns:
        List of tuples: (image_bytes, page_number, image_id, metadata)
    """
    if not PYMUPDF_AVAILABLE:
        logger.error("PyMuPDF not available")
        return []
    
    extractor = PyMuPDFImageExtractor()
    return extractor.extract_images_as_bytes(pdf_path)
