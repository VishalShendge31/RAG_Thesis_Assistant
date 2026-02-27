"""
Configuration management for RAG system
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Optional

# Load environment variables

load_dotenv()

# Base directories

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"

# Create directories if they don't exist

for dir_path in [DATA_DIR, MODEL_DIR, LOG_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
    
# Subdirectories

RAW_PDF_DIR = DATA_DIR / "raw_pdfs"
PROCESSED_DIR = DATA_DIR / "processed"
CHUNKS_DIR = PROCESSED_DIR / "chunks"
IMAGES_DIR = PROCESSED_DIR / "images"
FORMULAS_DIR = PROCESSED_DIR / "formulas"
METADATA_DIR = PROCESSED_DIR / "metadata"
VECTOR_DB_DIR = DATA_DIR / "chroma_db"

for dir_path in [RAW_PDF_DIR, CHUNKS_DIR, IMAGES_DIR, FORMULAS_DIR, METADATA_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


class LLMConfig(BaseModel):
    """LLM Configuration"""
    model_path: str = os.getenv("LLM_MODEL_PATH", str(MODEL_DIR / "llm" / "llama-2-7b-chat.Q4_K_M.gguf"))
    context_length: int = int(os.getenv("LLM_CONTEXT_LENGTH", 4096))
    gpu_layers: int = int(os.getenv("LLM_GPU_LAYERS", 20))
    temperature: float = float(os.getenv("LLM_TEMPERATURE", 0.1))
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", 512))
    top_p: float = 0.9
    repeat_penalty: float = 1.1


class EmbeddingConfig(BaseModel):
    """Embedding Configuration"""
    model_name: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    dimension: int = int(os.getenv("EMBEDDING_DIMENSION", 384))
    device: str = "cpu"  # Run embeddings on CPU to save GPU memory
    batch_size: int = 32


class VectorDBConfig(BaseModel):
    """Vector Database Configuration"""
    persist_directory: str = str(VECTOR_DB_DIR)
    collection_name: str = "research_papers"
    distance_metric: str = "cosine"


class ProcessingConfig(BaseModel):
    """Document Processing Configuration"""
    chunk_size: int = int(os.getenv("CHUNK_SIZE", 512))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 50))
    min_relevance_score: float = float(os.getenv("MIN_RELEVANCE_SCORE", 0.65))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", 5))
    batch_size: int = int(os.getenv("BATCH_SIZE", 4))
    max_image_size: int = int(os.getenv("MAX_IMAGE_SIZE", 1024))


class Config:
    """Main Configuration Class"""
    llm = LLMConfig()
    embedding = EmbeddingConfig()
    vector_db = VectorDBConfig()
    processing = ProcessingConfig()
    
    # Paths
    base_dir = BASE_DIR
    data_dir = DATA_DIR
    model_dir = MODEL_DIR
    log_dir = LOG_DIR
    raw_pdf_dir = RAW_PDF_DIR
    processed_dir = PROCESSED_DIR


# Create global config instance

config = Config()


if __name__ == "__main__":
    # Test configuration
    print("Configuration loaded successfully!")
    print(f"Base Directory: {config.base_dir}")
    print(f"LLM Model Path: {config.llm.model_path}")
    print(f"Embedding Model: {config.embedding.model_name}")
    print(f"Vector DB Path: {config.vector_db.persist_directory}")