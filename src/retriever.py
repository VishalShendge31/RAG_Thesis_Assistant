"""
Context retrieval with relevance filtering
"""
from typing import List, Dict, Any
from loguru import logger

from .config import config
from .vector_store import get_vector_store


class ContextRetriever:
    """Retrieve relevant context from vector store"""
    
    def __init__(self):
        """Initialize retriever"""
        self.vector_store = get_vector_store()
        self.min_relevance = config.processing.min_relevance_score
        self.top_k = config.processing.retrieval_top_k
        
        logger.info(f"ContextRetriever initialized (min_relevance={self.min_relevance}, top_k={self.top_k})")
    
    def retrieve(
        self, 
        query: str, 
        top_k: int = None,
        min_relevance: float = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant context for query
        
        Args:
            query: Query string
            top_k: Number of results (optional, uses config default)
            min_relevance: Minimum relevance score (optional, uses config default)
        
        Returns:
            List of relevant chunks with metadata
        """
        top_k = top_k or self.top_k
        min_relevance = min_relevance or self.min_relevance
        
        logger.info(f"Retrieving context for query: {query[:100]}...")
        
        # Query vector store
        results = self.vector_store.query(
            query_text=query,
            n_results=top_k,
            min_relevance=min_relevance
        )
        
        if not results:
            logger.warning("No relevant context found")
            return []
        
        logger.info(f"Retrieved {len(results)} relevant chunks")
        
        # Log relevance scores
        for idx, result in enumerate(results, 1):
            logger.debug(
                f"Result {idx}: similarity={result['similarity']:.3f}, "
                f"source={result['metadata']['pdf_name']}, "
                f"page={result['metadata']['page']}"
            )
        
        return results
    
    def format_context_with_citations(self, results: List[Dict[str, Any]]) -> str:
        """
        Format retrieved context with source citations
        
        Args:
            results: List of retrieval results
        
        Returns:
            Formatted context string with citations
        """
        if not results:
            return ""
        
        context_parts = []
        
        for idx, result in enumerate(results, start=1):
            text = result['text']
            metadata = result['metadata']
            similarity = result['similarity']
            
            # Format citation
            citation = (
                f"[Source {idx}: {metadata['pdf_name']}, "
                f"Page {metadata['page']}"
            )
            
            # Add section if available
            if metadata.get('section') and metadata['section'] != 'Unknown Section':
                citation += f", Section: {metadata['section']}"
            
            citation += f", Relevance: {similarity:.0%}]"
            
            # Format context block
            context_block = f"""
{citation}
{text}
---
"""
            context_parts.append(context_block)
        
        return "\n".join(context_parts)
    
    def get_source_summary(self, results: List[Dict[str, Any]]) -> Dict[str, List[int]]:
        """
        Get summary of sources used
        
        Args:
            results: List of retrieval results
        
        Returns:
            Dictionary mapping PDF names to page numbers
        """
        sources = {}
        
        for result in results:
            pdf_name = result['metadata']['pdf_name']
            page = result['metadata']['page']
            
            if pdf_name not in sources:
                sources[pdf_name] = []
            
            if page not in sources[pdf_name]:
                sources[pdf_name].append(page)
        
        # Sort page numbers
        for pdf_name in sources:
            sources[pdf_name].sort()
        
        return sources


# Global retriever instance

_retriever = None


def get_retriever() -> ContextRetriever:
    """Get or create global retriever instance"""
    global _retriever
    
    if _retriever is None:
        _retriever = ContextRetriever()
    
    return _retriever


if __name__ == "__main__":
    # Test retriever
    retriever = get_retriever()
    
    test_query = "What is machine learning?"
    results = retriever.retrieve(test_query)
    
    if results:
        print(f"Found {len(results)} results")
        print("\nFormatted context:")
        print(retriever.format_context_with_citations(results))
        
        print("\nSource summary:")
        print(retriever.get_source_summary(results))
    else:
        print("No results found. Please index some PDFs first.")