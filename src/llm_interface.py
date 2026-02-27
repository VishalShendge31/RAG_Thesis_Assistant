"""
LLM interface for grounded generation
"""
from llama_cpp import Llama
from typing import Dict, Any, Optional
from loguru import logger
import torch

from .config import config
from .retriever import get_retriever


# Grounded prompt template

GROUNDED_PROMPT_TEMPLATE = """You are a research paper assistant. You MUST follow these strict rules:

1. ONLY use information from the provided context below
2. DO NOT use any external knowledge or make assumptions  
3. If the context does not contain the answer, respond EXACTLY with: "I don't have this information in the uploaded papers."
4. For EVERY claim you make, cite the source using [Source: filename, Page X]
5. Quote relevant text when possible
6. Do not paraphrase beyond the provided context
7. Be precise and factual

---
CONTEXT FROM RESEARCH PAPERS:

{context}

---
QUESTION: {question}

INSTRUCTIONS:
- Answer ONLY based on the context above
- Cite sources for each statement: [Source: paper_name.pdf, Page X]
- If unsure or information is not in context, say "I don't have this information in the uploaded papers"
- Use direct quotes when appropriate
- Be concise but complete

ANSWER:"""


class LLMInterface:
    """Interface for LLM with grounded generation"""
    
    def __init__(self):
        """Initialize LLM"""
        logger.info(f"Loading LLM from: {config.llm.model_path}")
        
        try:
            self.llm = Llama(
                model_path=config.llm.model_path,
                n_ctx=config.llm.context_length,
                n_gpu_layers=config.llm.gpu_layers,
                verbose=False,
                n_threads=4
            )
            
            logger.info(
                f"LLM loaded successfully "
                f"(context_length={config.llm.context_length}, "
                f"gpu_layers={config.llm.gpu_layers})"
            )
            
        except Exception as e:
            logger.error(f"Failed to load LLM: {e}")
            raise
        
        # Get retriever
        self.retriever = get_retriever()
    
    def generate(
        self, 
        prompt: str, 
        max_tokens: int = None,
        temperature: float = None,
        stop: list = None
    ) -> str:
        """
        Generate text from prompt
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            stop: Stop sequences
        
        Returns:
            Generated text
        """
        max_tokens = max_tokens or config.llm.max_tokens
        temperature = temperature or config.llm.temperature
        stop = stop or ["Question:", "QUESTION:", "USER:", "\n\n\n"]
        
        logger.debug(f"Generating response (max_tokens={max_tokens}, temp={temperature})")
        
        try:
            response = self.llm(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=config.llm.top_p,
                repeat_penalty=config.llm.repeat_penalty,
                stop=stop,
                echo=False
            )
            
            generated_text = response['choices'][0]['text'].strip()
            
            logger.debug(f"Generated {len(generated_text)} characters")
            
            return generated_text
            
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return "Error generating response. Please try again."
    
    def query(
        self, 
        question: str,
        top_k: int = None,
        min_relevance: float = None
    ) -> Dict[str, Any]:
        """
        Query with grounded generation
        
        Args:
            question: User question
            top_k: Number of context chunks to retrieve
            min_relevance: Minimum relevance threshold
        
        Returns:
            Dictionary with answer, sources, and metadata
        """
        logger.info(f"Processing query: {question}")
        
        # Step 1: Retrieve context
        results = self.retriever.retrieve(
            question,
            top_k=top_k,
            min_relevance=min_relevance
        )
        
        # Step 2: Check if context found
        if not results:
            logger.warning("No relevant context found")
            return {
                'answer': "I don't have this information in the uploaded papers. Please upload relevant research papers or rephrase your question.",
                'sources': [],
                'context_used': [],
                'confidence': 0.0,
                'has_answer': False
            }
        
        # Step 3: Format context with citations
        context = self.retriever.format_context_with_citations(results)
        
        # Step 4: Create prompt
        prompt = GROUNDED_PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )
        
        # Check prompt length
        prompt_length = len(prompt)
        if prompt_length > config.llm.context_length * 3:  # Rough token estimate
            logger.warning(f"Prompt may be too long ({prompt_length} chars), truncating context")
            # Reduce results
            results = results[:3]
            context = self.retriever.format_context_with_citations(results)
            prompt = GROUNDED_PROMPT_TEMPLATE.format(
                context=context,
                question=question
            )
        
        # Step 5: Generate answer
        answer = self.generate(prompt)
        
        # Step 6: Verify grounding
        verification = self._verify_grounding(answer, results)
        
        # Step 7: Extract citations
        sources = self.retriever.get_source_summary(results)
        
        return {
            'answer': verification['answer'],
            'sources': sources,
            'context_used': results,
            'confidence': verification['confidence'],
            'has_answer': verification['grounded'],
            'relevance_scores': [r['similarity'] for r in results]
        }
    
    def _verify_grounding(
        self, 
        answer: str, 
        context_results: list
    ) -> Dict[str, Any]:
        """
        Verify that answer is grounded in context
        
        Args:
            answer: Generated answer
            context_results: Retrieved context chunks
        
        Returns:
            Verification results with confidence
        """
        import re
        
        # Check 1: "Don't have" response
        no_answer_phrases = [
            "i don't have",
            "not found in",
            "not mentioned in",
            "no information about",
            "cannot find",
            "not in the uploaded papers"
        ]
        
        if any(phrase in answer.lower() for phrase in no_answer_phrases):
            return {
                'answer': answer,
                'confidence': 1.0,
                'grounded': True
            }
        
        # Check 2: Has citations
        citation_pattern = r'\[Source:?[^\]]+\]'
        citations = re.findall(citation_pattern, answer)
        has_citations = len(citations) > 0
        
        if not has_citations:
            logger.warning("Answer lacks citations")
            answer = f"⚠️ **[Citation Warning]** {answer}\n\n*Note: This answer lacks proper source citations and may be unreliable.*"
            confidence = 0.5
        else:
            confidence = 0.9
            logger.info(f"Answer contains {len(citations)} citations")
        
        # Check 3: Content overlap with context
        context_text = " ".join([r['text'] for r in context_results]).lower()
        answer_lower = answer.lower()
        
        # Simple word overlap check
        answer_words = set(answer_lower.split())
        context_words = set(context_text.split())
        
        # Remove common words
        common_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        answer_words -= common_words
        context_words -= common_words
        
        if len(answer_words) > 0:
            overlap = len(answer_words & context_words) / len(answer_words)
        else:
            overlap = 0
        
        if overlap < 0.3:
            logger.warning(f"Low content overlap: {overlap:.2%}")
            answer = f"⚠️ **[Low Confidence - {overlap:.0%} overlap]** {answer}\n\n*Note: This answer may not be well-supported by the provided documents.*"
            confidence = min(confidence, 0.6)
        
        return {
            'answer': answer,
            'confidence': confidence,
            'grounded': confidence > 0.7
        }


# Global LLM interface instance

_llm_interface = None


def get_llm_interface() -> LLMInterface:
    """Get or create global LLM interface instance"""
    global _llm_interface
    
    if _llm_interface is None:
        _llm_interface = LLMInterface()
    
    return _llm_interface


if __name__ == "__main__":
    # Test LLM interface
    llm = get_llm_interface()
    
    test_question = "What is the main contribution of the paper?"
    
    result = llm.query(test_question)
    
    print(f"Question: {test_question}")
    print(f"\nAnswer: {result['answer']}")
    print(f"\nConfidence: {result['confidence']:.0%}")
    print(f"\nSources: {result['sources']}")