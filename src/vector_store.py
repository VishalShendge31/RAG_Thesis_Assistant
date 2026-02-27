"""
Vector database operations using ChromaDB
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
from loguru import logger
import numpy as np

from .config import config
from .document_processor import DocumentChunk
from .embeddings import get_embedding_model


class VectorStore:
    """ChromaDB vector store wrapper"""
    
    def __init__(self):
        """Initialize vector store"""
        logger.info("Initializing vector store...")
        
        # Create ChromaDB client
        self.client = chromadb.Client(Settings(
            persist_directory=config.vector_db.persist_directory,
            anonymized_telemetry=False
        ))
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=config.vector_db.collection_name,
            metadata={"hnsw:space": config.vector_db.distance_metric}
        )
        
        # Get embedding model
        self.embedding_model = get_embedding_model()
        
        logger.info(f"Vector store initialized with collection: {config.vector_db.collection_name}")
    
    def add_chunks(self, chunks: List[DocumentChunk]):
        """
        Add document chunks to vector store
        
        Args:
            chunks: List of DocumentChunk objects
        """
        if not chunks:
            logger.warning("No chunks to add")
            return
        
        logger.info(f"Adding {len(chunks)} chunks to vector store")
        
        # Extract texts
        texts = [chunk.text for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=config.embedding.batch_size,
            show_progress=True
        )
        
        # Prepare data for ChromaDB
        ids = [chunk.chunk_id for chunk in chunks]
        documents = texts
        metadatas = [
            {
                'pdf_name': chunk.pdf_name,
                'page': chunk.page_number,
                'chunk_index': chunk.chunk_index,
                'section': chunk.section,
                'type': chunk.chunk_type,
                'confidence': chunk.confidence
            }
            for chunk in chunks
        ]
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas
        )
        
        logger.info(f"Successfully added {len(chunks)} chunks")
    
    def query(
        self, 
        query_text: str, 
        n_results: int = 5,
        min_relevance: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Query vector store
        
        Args:
            query_text: Query string
            n_results: Number of results to return
            min_relevance: Minimum relevance score (0-1)
        
        Returns:
            List of results with metadata
        """
        logger.debug(f"Querying: {query_text}")
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode_single(query_text)
        
        # Query collection
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results * 2,  # Get more, then filter
            include=['documents', 'metadatas', 'distances']
        )
        
        # Process results
        processed_results = []
        
        for doc, metadata, distance in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            # Convert distance to similarity (cosine)
            similarity = 1 - distance
            
            # Filter by relevance
            if similarity >= min_relevance:
                processed_results.append({
                    'text': doc,
                    'metadata': metadata,
                    'similarity': similarity,
                    'distance': distance
                })
        
        # Sort by similarity
        processed_results.sort(key=lambda x: x['similarity'], reverse=True)
        
        # Return top n_results
        return processed_results[:n_results]
    
    def delete_pdf(self, pdf_name: str):
        """Delete all chunks from a specific PDF"""
        logger.info(f"Deleting chunks from {pdf_name}")
        
        # Get all IDs for this PDF
        results = self.collection.get(
            where={"pdf_name": pdf_name}
        )
        
        if results['ids']:
            self.collection.delete(ids=results['ids'])
            logger.info(f"Deleted {len(results['ids'])} chunks from {pdf_name}")
        else:
            logger.warning(f"No chunks found for {pdf_name}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about vector store"""
        count = self.collection.count()
        
        # Get all metadatas to analyze
        if count > 0:
            results = self.collection.get(limit=count)
            
            # Count PDFs
            pdf_names = set(m['pdf_name'] for m in results['metadatas'])
            
            # Count by type
            type_counts = {}
            for m in results['metadatas']:
                chunk_type = m.get('type', 'unknown')
                type_counts[chunk_type] = type_counts.get(chunk_type, 0) + 1
            
            return {
                'total_chunks': count,
                'num_pdfs': len(pdf_names),
                'pdf_names': list(pdf_names),
                'chunk_types': type_counts
            }
        
        return {'total_chunks': 0, 'num_pdfs': 0}


# Global vector store instance

_vector_store = None


def get_vector_store() -> VectorStore:
    """Get or create global vector store instance"""
    global _vector_store
    
    if _vector_store is None:
        _vector_store = VectorStore()
    
    return _vector_store


if __name__ == "__main__":
    # Test vector store
    store = get_vector_store()
    
    stats = store.get_stats()
    print(f"Vector store stats: {stats}")