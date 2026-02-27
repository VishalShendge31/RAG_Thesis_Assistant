"""
Citation management and formatting
"""
import re
from typing import List, Dict, Any
from loguru import logger


class CitationManager:
    """Manage and format citations"""
    
    @staticmethod
    def extract_citations(text: str) -> List[Dict[str, Any]]:
        """
        Extract all citations from text
        
        Args:
            text: Text containing citations
        
        Returns:
            List of citation dictionaries
        """
        citations = []
        
        # Pattern: [Source: filename.pdf, Page X]
        pattern = r'\[Source:?\s*([^,\]]+),?\s*Page\s*(\d+)[^\]]*\]'
        matches = re.findall(pattern, text, re.IGNORECASE)
        
        for pdf_name, page_num in matches:
            citations.append({
                'pdf': pdf_name.strip(),
                'page': int(page_num),
                'type': 'explicit'
            })
        
        return citations
    
    @staticmethod
    def format_citations_bibliography(sources: Dict[str, List[int]]) -> str:
        """
        Format sources as bibliography
        
        Args:
            sources: Dictionary mapping PDF names to page numbers
        
        Returns:
            Formatted bibliography string
        """
        if not sources:
            return "No sources cited."
        
        bib_parts = ["## 📚 References\n"]
        
        for idx, (pdf, pages) in enumerate(sorted(sources.items()), start=1):
            pages_sorted = sorted(set(pages))
            
            if len(pages_sorted) == 1:
                pages_str = f"p. {pages_sorted[0]}"
            elif len(pages_sorted) <= 3:
                pages_str = ", ".join([f"p. {p}" for p in pages_sorted])
            else:
                pages_str = f"pp. {pages_sorted[0]}-{pages_sorted[-1]}"
            
            bib_parts.append(f"{idx}. **{pdf}** - {pages_str}")
        
        return "\n".join(bib_parts)
    
    @staticmethod
    def format_inline_citations(sources: Dict[str, List[int]]) -> str:
        """
        Format sources as inline citations
        
        Args:
            sources: Dictionary mapping PDF names to page numbers
        
        Returns:
            Formatted inline citation string
        """
        if not sources:
            return ""
        
        citations = []
        for pdf, pages in sorted(sources.items()):
            pages_sorted = sorted(set(pages))
            pages_str = ", ".join([str(p) for p in pages_sorted])
            citations.append(f"[{pdf}: {pages_str}]")
        
        return " ".join(citations)
    
    @staticmethod
    def format_response_with_citations(
        answer: str,
        sources: Dict[str, List[int]],
        confidence: float,
        context_snippets: List[str] = None
    ) -> str:
        """
        Format complete response with citations
        
        Args:
            answer: Generated answer
            sources: Source dictionary
            confidence: Confidence score
            context_snippets: Optional context snippets
        
        Returns:
            Fully formatted response
        """
        response_parts = []
        
        # Add answer
        response_parts.append("## 📝 Answer\n")
        response_parts.append(answer)
        response_parts.append("\n")
        
        # Add confidence indicator
        if confidence < 0.7:
            response_parts.append(
                f"\n⚠️ **Confidence: {confidence:.0%}** - "
                "Answer may be incomplete or uncertain.\n"
            )
        elif confidence >= 0.9:
            response_parts.append(f"\n✅ **High Confidence ({confidence:.0%})**\n")
        
        # Add bibliography
        response_parts.append("\n---\n")
        response_parts.append(CitationManager.format_citations_bibliography(sources))
        
        # Optionally add context snippets
        if context_snippets:
            response_parts.append("\n\n---\n")
            response_parts.append("## 🔍 Source Passages\n")
            for idx, snippet in enumerate(context_snippets, 1):
                response_parts.append(f"\n**Passage {idx}:**")
                response_parts.append(f"```\n{snippet}\n```")
        
        return "\n".join(response_parts)
    
    @staticmethod
    def validate_citations(answer: str, sources: Dict[str, List[int]]) -> Dict[str, Any]:
        """
        Validate that citations in answer match retrieved sources
        
        Args:
            answer: Generated answer
            sources: Retrieved sources
        
        Returns:
            Validation results
        """
        extracted = CitationManager.extract_citations(answer)
        
        valid_citations = []
        invalid_citations = []
        
        for citation in extracted:
            pdf = citation['pdf']
            page = citation['page']
            
            if pdf in sources and page in sources[pdf]:
                valid_citations.append(citation)
            else:
                invalid_citations.append(citation)
        
        return {
            'total_citations': len(extracted),
            'valid_citations': len(valid_citations),
            'invalid_citations': len(invalid_citations),
            'is_valid': len(invalid_citations) == 0,
            'invalid_list': invalid_citations
        }


if __name__ == "__main__":
    # Test citation manager
    cm = CitationManager()
    
    # Test text with citations
    test_text = """
    The transformer architecture was introduced in 2017 [Source: attention_is_all_you_need.pdf, Page 3].
    It uses self-attention mechanisms [Source: attention_is_all_you_need.pdf, Page 5].
    """
    
    citations = cm.extract_citations(test_text)
    print(f"Extracted citations: {citations}")
    
    # Test bibliography formatting
    sources = {
        'attention_is_all_you_need.pdf': [3, 5, 7],
        'bert_paper.pdf': [2, 4]
    }
    
    bib = cm.format_citations_bibliography(sources)
    print(f"\nBibliography:\n{bib}")
    
    # Test validation
    validation = cm.validate_citations(test_text, sources)
    print(f"\nValidation: {validation}")