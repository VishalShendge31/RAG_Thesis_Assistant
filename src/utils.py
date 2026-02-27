"""
Utility functions for RAG system
"""
import hashlib
import json
import re
from pathlib import Path
from typing import List, Dict, Any
from loguru import logger
import sys

# Setup logging

logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>"
)
logger.add(
    "logs/rag_system_{time}.log",
    rotation="100 MB",
    retention="10 days",
    compression="zip"
)


def generate_chunk_id(pdf_name: str, page_num: int, chunk_index: int) -> str:
    """Generate unique chunk ID"""
    base = f"{pdf_name}_p{page_num}_c{chunk_index}"
    return hashlib.md5(base.encode()).hexdigest()


def clean_text(text: str) -> str:
    """Clean and normalize text"""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep punctuation
    text = re.sub(r'[^\w\s\.,;:!?()-]', '', text)
    
    # Strip
    text = text.strip()
    
    return text


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks
    
    Args:
        text: Input text
        chunk_size: Maximum chunk size in characters
        overlap: Overlap between chunks
    
    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Try to break at sentence boundary
        if end < len(text):
            # Look for sentence ending
            for punct in ['. ', '.\n', '! ', '? ']:
                last_punct = text[start:end].rfind(punct)
                if last_punct != -1:
                    end = start + last_punct + 1
                    break
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap
    
    return chunks


def extract_section_title(page_text: str, chunk_text: str) -> str:
    """
    Extract section title from page text around the chunk
    
    Args:
        page_text: Full page text
        chunk_text: Specific chunk text
    
    Returns:
        Section title or "Unknown"
    """
    # Find chunk position in page
    chunk_pos = page_text.find(chunk_text[:50])
    
    if chunk_pos == -1:
        return "Unknown Section"
    
    # Look backwards for section header patterns
    text_before = page_text[:chunk_pos]
    
    # Common section patterns
    patterns = [
        r'\n(\d+\.?\s+[A-Z][^\n]{5,50})\n',  # "1. Introduction"
        r'\n([A-Z][A-Z\s]{5,50})\n',          # "INTRODUCTION"
        r'\n([A-Z][a-z\s]{5,50})\n',          # "Introduction"
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text_before)
        if matches:
            return matches[-1].strip()
    
    return "Unknown Section"


def save_json(data: Dict[Any, Any], filepath: Path):
    """Save data as JSON"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: Path) -> Dict[Any, Any]:
    """Load JSON data"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def format_size(bytes_size: int) -> str:
    """Format bytes to human readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_size < 1024:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024
    return f"{bytes_size:.2f} TB"


def sanitize_filename(filename: str) -> str:
    """Sanitize filename to remove invalid characters"""
    # Remove invalid characters
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    # Limit length
    if len(filename) > 200:
        name, ext = filename.rsplit('.', 1)
        filename = name[:195] + '.' + ext
    return filename


if __name__ == "__main__":
    # Test utilities
    test_text = "This is a test. " * 100
    chunks = chunk_text(test_text, chunk_size=200, overlap=20)
    logger.info(f"Created {len(chunks)} chunks from test text")
    
    chunk_id = generate_chunk_id("test.pdf", 1, 0)
    logger.info(f"Generated chunk ID: {chunk_id}")