"""
Document processing module for PDF parsing and extraction
"""
import fitz  # PyMuPDF
import pdfplumber
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from PIL import Image
import io
from loguru import logger

from .config import config
from .utils import clean_text, chunk_text, extract_section_title, generate_chunk_id, sanitize_filename


@dataclass
class DocumentChunk:
    """Document chunk with full citation metadata"""
    chunk_id: str
    text: str
    pdf_name: str
    page_number: int
    chunk_index: int
    section: str
    chunk_type: str  # 'text', 'formula', 'table', 'image_caption'
    confidence: float
    char_count: int
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)


class PDFProcessor:
    """PDF processing with multimodal extraction"""
    
    def __init__(self):
        self.chunk_size = config.processing.chunk_size
        self.chunk_overlap = config.processing.chunk_overlap
        logger.info("PDFProcessor initialized")
    
    def process_pdf(self, pdf_path: Path) -> List[DocumentChunk]:
        """
        Process PDF and extract all content with citations
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            List of DocumentChunk objects
        """
        logger.info(f"Processing PDF: {pdf_path.name}")
        
        all_chunks = []
        pdf_name = pdf_path.name
        
        try:
            # Open PDF with PyMuPDF
            doc = fitz.open(pdf_path)
            
            logger.info(f"PDF has {len(doc)} pages")
            
            # Process each page
            for page_num in range(len(doc)):
                page = doc[page_num]
                page_number = page_num + 1
                
                # Extract text
                text_chunks = self._extract_text_chunks(
                    page, pdf_name, page_number
                )
                all_chunks.extend(text_chunks)
                
                # Extract images
                image_chunks = self._extract_images(
                    page, pdf_name, page_number
                )
                all_chunks.extend(image_chunks)
            
            doc.close()
            
            logger.info(f"Extracted {len(all_chunks)} chunks from {pdf_name}")
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            raise
        
        return all_chunks
    
    def _extract_text_chunks(
        self, 
        page: fitz.Page, 
        pdf_name: str, 
        page_number: int
    ) -> List[DocumentChunk]:
        """Extract and chunk text from page"""
        
        # Get page text
        full_text = page.get_text()
        
        if not full_text.strip():
            logger.warning(f"No text found on page {page_number} of {pdf_name}")
            return []
        
        # Clean text
        cleaned_text = clean_text(full_text)
        
        # Split into chunks
        text_chunks = chunk_text(
            cleaned_text, 
            chunk_size=self.chunk_size, 
            overlap=self.chunk_overlap
        )
        
        # Create DocumentChunk objects
        chunks = []
        for idx, text in enumerate(text_chunks):
            
            # Extract section title
            section = extract_section_title(full_text, text)
            
            # Generate unique ID
            chunk_id = generate_chunk_id(pdf_name, page_number, idx)
            
            chunk = DocumentChunk(
                chunk_id=chunk_id,
                text=text,
                pdf_name=pdf_name,
                page_number=page_number,
                chunk_index=idx,
                section=section,
                chunk_type='text',
                confidence=1.0,
                char_count=len(text)
            )
            
            chunks.append(chunk)
        
        return chunks
    
    def _extract_images(
        self, 
        page: fitz.Page, 
        pdf_name: str, 
        page_number: int
    ) -> List[DocumentChunk]:
        """Extract images from page and create placeholders"""
        
        chunks = []
        
        try:
            # Get all images on page
            image_list = page.get_images()
            
            for img_idx, img_info in enumerate(image_list):
                xref = img_info[0]
                
                # Extract image
                base_image = page.parent.extract_image(xref)
                image_bytes = base_image["image"]
                
                # Save image
                image_filename = f"{pdf_name.replace('.pdf', '')}_p{page_number}_img{img_idx}.png"
                image_path = config.processed_dir / "images" / sanitize_filename(image_filename)
                
                with open(image_path, "wb") as img_file:
                    img_file.write(image_bytes)
                
                # Create placeholder chunk for image
                chunk_id = f"{pdf_name}_p{page_number}_img{img_idx}"
                
                chunk = DocumentChunk(
                    chunk_id=chunk_id,
                    text=f"[IMAGE: {image_filename}] Figure on page {page_number}",
                    pdf_name=pdf_name,
                    page_number=page_number,
                    chunk_index=img_idx,
                    section="Figure",
                    chunk_type='image_caption',
                    confidence=0.8,
                    char_count=len(image_filename)
                )
                
                chunks.append(chunk)
                
                logger.debug(f"Extracted image {img_idx} from page {page_number}")
        
        except Exception as e:
            logger.warning(f"Error extracting images from page {page_number}: {e}")
        
        return chunks


def process_and_save_pdf(pdf_path: Path) -> List[DocumentChunk]:
    """
    Process PDF and save chunks to disk
    
    Args:
        pdf_path: Path to PDF file
    
    Returns:
        List of DocumentChunk objects
    """
    processor = PDFProcessor()
    chunks = processor.process_pdf(pdf_path)
    
    # Save metadata
    metadata_file = config.metadata_dir / f"{pdf_path.stem}_metadata.json"
    
    metadata = {
        'pdf_name': pdf_path.name,
        'num_chunks': len(chunks),
        'chunks': [chunk.to_dict() for chunk in chunks]
    }
    
    from .utils import save_json
    save_json(metadata, metadata_file)
    
    logger.info(f"Saved metadata to {metadata_file}")
    
    return chunks


if __name__ == "__main__":
    # Test document processor
    test_pdf = config.raw_pdf_dir / "test.pdf"
    
    if test_pdf.exists():
        chunks = process_and_save_pdf(test_pdf)
        print(f"Processed {len(chunks)} chunks")
        print(f"First chunk: {chunks[0].text[:200]}")
    else:
        print(f"Place a test PDF at: {test_pdf}")