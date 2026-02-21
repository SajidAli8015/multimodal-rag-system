"""
Image processing module using Gemini Vision for OCR and visual understanding.
Handles image extraction from documents, OCR, and visual content analysis.
"""
import os
import base64
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import hashlib
from io import BytesIO

import google.generativeai as genai
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class ImageContent:
    """Represents processed image content with metadata."""
    image_id: str
    description: str
    ocr_text: str
    image_type: str  # chart, diagram, photo, scanned_text, etc.
    page_number: Optional[int] = None
    source_file: str = ""
    image_path: Optional[str] = None
    caption: Optional[str] = None
    metadata: Dict[str, Any] = None


class ImageProcessor:
    """Process images using Gemini Vision API for OCR and understanding."""
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-2.5-flash"):
        """
        Initialize the image processor.
        
        Args:
            api_key: Google API key (defaults to GEMINI_API_KEY env var)
            model_name: Gemini vision model to use (default: gemini-2.5-flash)
                       All Gemini 2.0+ models support multimodal/vision natively.
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model_name)
        self.model_name = model_name
        
        logger.info(f"ImageProcessor initialized with model: {model_name}")
    
    def process_image(
        self, 
        image_data: bytes,
        source_file: str,
        page_number: Optional[int] = None,
        caption: Optional[str] = None,
        page_context: Optional[str] = None
    ) -> ImageContent:
        """
        Process a single image with Gemini Vision.
        
        Args:
            image_data: Raw image bytes
            source_file: Source document filename
            page_number: Page number where image appears
            caption: Image caption if available
            page_context: Surrounding text from the page for context
            
        Returns:
            ImageContent with OCR text and description
        """
        try:
            # Load image
            image = Image.open(BytesIO(image_data))
            
            # Generate unique image ID
            image_hash = hashlib.md5(image_data).hexdigest()[:12]
            image_id = f"{Path(source_file).stem}_img_{image_hash}"
            
            # Determine image type and process accordingly
            image_type = self._classify_image_type(image, caption, page_context)
            
            # Extract text (OCR)
            ocr_text = self._extract_text(image)
            
            # Get visual description
            description = self._describe_image(image, image_type, caption, page_context)
            
            logger.info(f"Processed image {image_id}: type={image_type}, OCR={len(ocr_text)} chars, desc={len(description)} chars")
            
            return ImageContent(
                image_id=image_id,
                description=description,
                ocr_text=ocr_text,
                image_type=image_type,
                page_number=page_number,
                source_file=source_file,
                caption=caption,
                metadata={
                    'width': image.width,
                    'height': image.height,
                    'format': image.format,
                    'mode': image.mode
                }
            )
            
        except Exception as e:
            logger.error(f"Error processing image: {e}")
            raise
    
    def _classify_image_type(self, image: Image.Image, caption: Optional[str] = None, page_context: Optional[str] = None) -> str:
        """
        Classify the type of image using Gemini Vision.
        
        Returns:
            Image type: chart, diagram, photo, scanned_text, table, flowchart, etc.
        """
        try:
            prompt = """Classify this image into ONE of these categories:
- chart (bar chart, line graph, pie chart, etc.)
- diagram (technical diagram, architecture diagram, flowchart)
- table (data table, spreadsheet)
- scanned_text (scanned document page with text)
- photo (photograph, picture)
- screenshot (computer screen capture)
- illustration (drawing, artwork)
- map (geographic map, floor plan)
- other

Respond with ONLY the category name, nothing else."""
            
            # Add document context if available
            if page_context:
                # Truncate context to avoid token limits (first 1000 chars)
                context_snippet = page_context[:1000]
                prompt = f"""Document context from this page:
{context_snippet}

---

Classify this image into ONE of these categories:
- chart (bar chart, line graph, pie chart, etc.)
- diagram (technical diagram, architecture diagram, flowchart)
- table (data table, spreadsheet)
- scanned_text (scanned document page with text)
- photo (photograph, picture)
- screenshot (computer screen capture)
- illustration (drawing, artwork)
- map (geographic map, floor plan)
- other

Respond with ONLY the category name, nothing else."""

            response = self.model.generate_content([prompt, image])
            
            # Handle both simple and complex responses
            try:
                image_type = response.text.strip().lower()
            except ValueError:
                # Complex response, extract from parts
                image_type = ''.join([part.text for part in response.parts if hasattr(part, 'text')]).strip().lower()
            
            # Validate response
            valid_types = {'chart', 'diagram', 'table', 'scanned_text', 'photo', 'screenshot', 'illustration', 'map', 'other'}
            if image_type not in valid_types:
                image_type = 'other'
            
            return image_type
            
        except Exception as e:
            logger.warning(f"Image classification failed: {e}, defaulting to 'other'")
            return 'other'
    
    def _extract_text(self, image: Image.Image) -> str:
        """
        Extract all visible text from the image using OCR.
        
        Returns:
            Extracted text
        """
        try:
            prompt = """Extract ALL visible text from this image.
Include:
- All text content (paragraphs, headings, labels)
- Text in tables, charts, diagrams
- Captions and annotations
- Any visible numbers, dates, or references

Preserve the reading order and structure as much as possible.
If there is no text, return an empty response.

Extracted text:"""

            response = self.model.generate_content([prompt, image])
            
            # Handle both simple and complex responses
            try:
                text = response.text.strip()
            except ValueError:
                # Complex response, extract from parts
                text = ''.join([part.text for part in response.parts if hasattr(part, 'text')]).strip()
            
            return text if text and text.lower() != "none" else ""
            
        except Exception as e:
            logger.warning(f"OCR extraction failed: {e}")
            return ""
    
    def _describe_image(self, image: Image.Image, image_type: str, caption: Optional[str] = None, page_context: Optional[str] = None) -> str:
        """
        Generate a detailed description of the image's visual content.
        
        Args:
            image: PIL Image object
            image_type: Classified image type
            caption: Optional caption from document
            page_context: Surrounding text from the page for context
            
        Returns:
            Detailed description
        """
        try:
            # Customize prompt based on image type
            prompts = {
                'chart': """Describe this chart in detail:
1. Chart type (bar, line, pie, etc.)
2. What data is being shown
3. Key insights or trends
4. Axis labels and units
5. Legend information
Be specific about numbers and values.""",
                
                'diagram': """Describe this diagram in detail:
1. What system/concept is illustrated
2. Main components and their relationships
3. Flow or connections between elements
4. Any labels or annotations
5. Purpose or function being shown""",
                
                'table': """Describe this table:
1. Number of rows and columns
2. Column headers
3. Type of data shown
4. Key values or patterns
5. Purpose of the table""",
                
                'scanned_text': """Describe this scanned document:
1. Document type (letter, form, report, etc.)
2. Main sections or structure
3. Visible headings
4. Overall layout
Note: OCR will handle text extraction separately.""",
                
                'photo': """Describe this photograph:
1. Main subject or focus
2. Setting or environment
3. Notable objects or features
4. Context or purpose
5. Any text or labels visible""",
                
                'other': """Describe this image in detail:
1. What is shown
2. Main elements or components
3. Purpose or context
4. Any notable features
5. Relevant information for understanding"""
            }
            
            prompt = prompts.get(image_type, prompts['other'])
            
            # Add page context if available (helps Gemini understand technical context)
            if page_context:
                # Truncate to reasonable length (first 2000 chars)
                context_snippet = page_context[:2000]
                prompt = f"""DOCUMENT CONTEXT (from the same page as this image):
{context_snippet}

--- Now describe the image shown, considering the above document context ---

{prompt}"""
            
            # Add caption context if available
            if caption:
                prompt = f"Caption: {caption}\n\n{prompt}"
            
            response = self.model.generate_content([prompt, image])
            
            # Handle both simple and complex responses
            try:
                description = response.text.strip()
            except ValueError:
                # Complex response, extract from parts
                description = ''.join([part.text for part in response.parts if hasattr(part, 'text')]).strip()
            
            return description
            
        except Exception as e:
            logger.warning(f"Image description failed: {e}")
            return f"Image type: {image_type}" + (f", Caption: {caption}" if caption else "")
    
    def process_document_images(
        self, 
        docling_result: Dict[str, Any],
        source_file: str
    ) -> List[ImageContent]:
        """
        Extract and process all images from a Docling document result.
        
        Args:
            docling_result: Docling ConversionResult or dict representation
            source_file: Source document filename
            
        Returns:
            List of processed ImageContent objects
        """
        processed_images = []
        
        try:
            # Access pictures from Docling result
            pictures = docling_result.document.pictures if hasattr(docling_result, 'document') else []
            doc = docling_result.document if hasattr(docling_result, 'document') else None
            
            logger.info(f"Found {len(pictures)} images in {source_file}")
            
            for idx, picture in enumerate(pictures):
                try:
                    # Get image data - pass the document object
                    image_data = picture.get_image(doc=doc)  # Returns PIL Image
                    
                    if image_data is None:
                        logger.warning(f"Image {idx} from {source_file} has no image data, skipping")
                        continue
                    
                    # Convert PIL Image to bytes
                    img_byte_arr = BytesIO()
                    image_data.save(img_byte_arr, format='PNG')
                    image_bytes = img_byte_arr.getvalue()
                    
                    # Get page number and caption
                    page_number = None
                    if hasattr(picture, 'prov') and len(picture.prov) > 0:
                        page_number = picture.prov[0].page_no if hasattr(picture.prov[0], 'page_no') else None
                    
                    caption = picture.caption_text() if hasattr(picture, 'caption_text') and callable(picture.caption_text) else None
                    
                    # Process image
                    image_content = self.process_image(
                        image_data=image_bytes,
                        source_file=source_file,
                        page_number=page_number,
                        caption=caption
                    )
                    
                    processed_images.append(image_content)
                    
                except Exception as e:
                    logger.warning(f"Failed to process image {idx} from {source_file}: {e}")
                    continue
            
            logger.info(f"Successfully processed {len(processed_images)}/{len(pictures)} images from {source_file}")
            
        except Exception as e:
            logger.error(f"Error extracting images from document: {e}")
        
        return processed_images
    
    def save_image(self, image_data: bytes, output_path: str) -> str:
        """
        Save image to disk.
        
        Args:
            image_data: Raw image bytes
            output_path: Path to save the image
            
        Returns:
            Path where image was saved
        """
        try:
            image = Image.open(BytesIO(image_data))
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            image.save(output_path)
            logger.info(f"Saved image to {output_path}")
            
            return str(output_path)
            
        except Exception as e:
            logger.error(f"Failed to save image: {e}")
            raise
