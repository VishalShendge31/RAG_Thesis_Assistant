"""
Command-line interface for RAG Thesis Assistant
"""
import sys
from pathlib import Path
import argparse
from loguru import logger

# Add src to path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config import config
from src.document_processor import process_and_save_pdf
from src.vector_store import get_vector_store
from src.llm_interface import get_llm_interface
from src.citation_manager import CitationManager


def index_pdf(pdf_path: str):
    """Index a PDF file"""
    pdf_path = Path(pdf_path)
    
    if not pdf_path.exists():
        logger.error(f"PDF not found: {pdf_path}")
        return
    
    logger.info(f"Indexing {pdf_path.name}...")
    
    try:
        # Process PDF
        chunks = process_and_save_pdf(pdf_path)
        
        # Add to vector store
        vector_store = get_vector_store()
        vector_store.add_chunks(chunks)
        
        logger.success(f"✅ Successfully indexed {pdf_path.name} ({len(chunks)} chunks)")
        
    except Exception as e:
        logger.error(f"Failed to index {pdf_path.name}: {e}")


def query_system(question: str, top_k: int = 5, min_relevance: float = 0.65):
    """Query the RAG system"""
    logger.info(f"Querying: {question}")
    
    try:
        # Get LLM interface
        llm = get_llm_interface()
        
        # Query
        result = llm.query(question, top_k=top_k, min_relevance=min_relevance)
        
        # Format response
        cm = CitationManager()
        formatted = cm.format_response_with_citations(
            answer=result['answer'],
            sources=result['sources'],
            confidence=result['confidence']
        )
        
        print("\n" + "="*80)
        print(formatted)
        print("="*80 + "\n")
        
    except Exception as e:
        logger.error(f"Query failed: {e}")


def show_stats():
    """Show database statistics"""
    vector_store = get_vector_store()
    stats = vector_store.get_stats()
    
    print("\n" + "="*80)
    print("DATABASE STATISTICS")
    print("="*80)
    print(f"Total Chunks: {stats['total_chunks']}")
    print(f"Number of PDFs: {stats['num_pdfs']}")
    
    if stats['num_pdfs'] > 0:
        print(f"\nIndexed PDFs:")
        for pdf in stats['pdf_names']:
            print(f"  - {pdf}")
        
        print(f"\nChunk Types:")
        for chunk_type, count in stats['chunk_types'].items():
            print(f"  - {chunk_type}: {count}")
    
    print("="*80 + "\n")


def interactive_mode():
    """Start interactive query mode"""
    logger.info("Starting interactive mode (type 'exit' to quit)")
    
    llm = get_llm_interface()
    cm = CitationManager()
    
    print("\n" + "="*80)
    print("RAG THESIS ASSISTANT - Interactive Mode")
    print("="*80)
    print("Type your questions below. Type 'exit' to quit.\n")
    
    while True:
        try:
            question = input("Question: ").strip()
            
            if question.lower() in ['exit', 'quit', 'q']:
                print("Goodbye!")
                break
            
            if not question:
                continue
            
            print("\n🔍 Searching...")
            
            result = llm.query(question)
            
            formatted = cm.format_response_with_citations(
                answer=result['answer'],
                sources=result['sources'],
                confidence=result['confidence']
            )
            
            print("\n" + "-"*80)
            print(formatted)
            print("-"*80 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}")
            print(f"❌ Error: {e}\n")


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="RAG Thesis Assistant - Command Line Interface"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Index command
    index_parser = subparsers.add_parser('index', help='Index a PDF file')
    index_parser.add_argument('pdf_path', type=str, help='Path to PDF file')
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Query the system')
    query_parser.add_argument('question', type=str, help='Question to ask')
    query_parser.add_argument('--top-k', type=int, default=5, help='Number of results')
    query_parser.add_argument('--min-relevance', type=float, default=0.65, help='Minimum relevance score')
    
    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Show database statistics')
    
    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Start interactive mode')
    
    args = parser.parse_args()
    
    if args.command == 'index':
        index_pdf(args.pdf_path)
    
    elif args.command == 'query':
        query_system(args.question, top_k=args.top_k, min_relevance=args.min_relevance)
    
    elif args.command == 'stats':
        show_stats()
    
    elif args.command == 'interactive':
        interactive_mode()
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()