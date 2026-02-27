"""
Streamlit web interface for RAG Thesis Assistant
"""
import streamlit as st
from pathlib import Path
import time
from loguru import logger
import sys

# Add src to path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config import config
from src.document_processor import process_and_save_pdf
from src.vector_store import get_vector_store
from src.llm_interface import get_llm_interface
from src.citation_manager import CitationManager

# Page config

st.set_page_config(
    page_title="RAG Thesis Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .citation {
        background-color: #e8f4f8;
        padding: 0.5rem;
        border-left: 3px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state

if 'vector_store' not in st.session_state:
    st.session_state.vector_store = get_vector_store()

if 'llm' not in st.session_state:
    with st.spinner("🔄 Loading AI models... (this may take a minute)"):
        st.session_state.llm = get_llm_interface()

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'indexed_pdfs' not in st.session_state:
    st.session_state.indexed_pdfs = []

# Main header

st.markdown('<div class="main-header">📚 RAG Thesis Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<p style="text-align: center; color: #666;">Answers ONLY from your uploaded papers with proper citations</p>',
    unsafe_allow_html=True
)

# Sidebar

with st.sidebar:
    st.header("📁 Document Management")
    
    # Upload PDFs
    uploaded_files = st.file_uploader(
        "Upload Research Papers (PDF)",
        type=['pdf'],
        accept_multiple_files=True,
        help="Upload one or more PDF research papers"
    )
    
    if uploaded_files:
        if st.button("📥 Process & Index Papers", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            newly_indexed = []
            
            for idx, pdf_file in enumerate(uploaded_files):
                # Check if already indexed
                if pdf_file.name in st.session_state.indexed_pdfs:
                    status_text.warning(f"⚠️ {pdf_file.name} already indexed, skipping...")
                    time.sleep(0.5)
                    continue
                
                status_text.info(f"📄 Processing {pdf_file.name}...")
                
                # Save PDF temporarily
                pdf_path = config.raw_pdf_dir / pdf_file.name
                with open(pdf_path, 'wb') as f:
                    f.write(pdf_file.getbuffer())
                
                try:
                    # Process PDF
                    chunks = process_and_save_pdf(pdf_path)
                    
                    # Add to vector store
                    st.session_state.vector_store.add_chunks(chunks)
                    
                    # Mark as indexed
                    st.session_state.indexed_pdfs.append(pdf_file.name)
                    newly_indexed.append(pdf_file.name)
                    
                    status_text.success(f"✅ Indexed {pdf_file.name} ({len(chunks)} chunks)")
                    
                except Exception as e:
                    status_text.error(f"❌ Error processing {pdf_file.name}: {str(e)}")
                    logger.error(f"Error processing {pdf_file.name}: {e}")
                
                # Update progress
                progress_bar.progress((idx + 1) / len(uploaded_files))
                time.sleep(0.5)
            
            if newly_indexed:
                st.success(f"🎉 Successfully indexed {len(newly_indexed)} papers!")
            else:
                st.info("No new papers to index.")
    
    st.divider()
    
    # Show indexed papers
    st.subheader("📚 Indexed Papers")
    
    if st.session_state.indexed_pdfs:
        for pdf_name in st.session_state.indexed_pdfs:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.text(f"✓ {pdf_name}")
            with col2:
                if st.button("🗑️", key=f"del_{pdf_name}", help=f"Delete {pdf_name}"):
                    st.session_state.vector_store.delete_pdf(pdf_name)
                    st.session_state.indexed_pdfs.remove(pdf_name)
                    st.rerun()
    else:
        st.info("No papers indexed yet. Upload PDFs above!")
    
    st.divider()
    
    # Statistics
    st.subheader("📊 Statistics")
    stats = st.session_state.vector_store.get_stats()
    st.metric("Total Chunks", stats.get('total_chunks', 0))
    st.metric("Indexed Papers", stats.get('num_pdfs', 0))
    
    st.divider()
    
    # Settings
    st.subheader("⚙️ Settings")
    
    top_k = st.slider(
        "Number of sources to retrieve",
        min_value=1,
        max_value=10,
        value=5,
        help="How many relevant chunks to retrieve for each query"
    )
    
    min_relevance = st.slider(
        "Minimum relevance score",
        min_value=0.0,
        max_value=1.0,
        value=0.65,
        step=0.05,
        help="Minimum similarity score for retrieved chunks"
    )
    
    show_context = st.checkbox(
        "Show source passages",
        value=False,
        help="Display the actual passages used to generate the answer"
    )
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# Main content area

tab1, tab2, tab3 = st.tabs(["💬 Chat", "📖 About", "🔧 Advanced"])

with tab1:
    # Chat interface
    st.subheader("Ask Questions About Your Papers")
    
    # Display chat history
    for message in st.session_state.chat_history:
        if message['role'] == 'user':
            with st.chat_message("user"):
                st.markdown(message['content'])
        else:
            with st.chat_message("assistant"):
                st.markdown(message['content'])
                
                # Show metadata if available
                if 'metadata' in message:
                    with st.expander("📊 Response Details"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Confidence", f"{message['metadata']['confidence']:.0%}")
                        with col2:
                            st.metric("Sources Used", len(message['metadata']['sources']))
                        
                        if show_context and 'context_snippets' in message['metadata']:
                            st.markdown("**Source Passages:**")
                            for idx, snippet in enumerate(message['metadata']['context_snippets'], 1):
                                st.text_area(
                                    f"Passage {idx}",
                                    snippet,
                                    height=100,
                                    key=f"snippet_{len(st.session_state.chat_history)}_{idx}"
                                )
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your research papers..."):
        # Check if papers are indexed
        if not st.session_state.indexed_pdfs:
            st.warning("⚠️ Please upload and index at least one PDF first!")
        else:
            # Add user message to history
            st.session_state.chat_history.append({
                'role': 'user',
                'content': prompt
            })
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("🔍 Searching papers and generating answer..."):
                    try:
                        # Query LLM
                        result = st.session_state.llm.query(
                            prompt,
                            top_k=top_k,
                            min_relevance=min_relevance
                        )
                        
                        # Format response
                        cm = CitationManager()
                        formatted_response = cm.format_response_with_citations(
                            answer=result['answer'],
                            sources=result['sources'],
                            confidence=result['confidence'],
                            context_snippets=[r['text'][:300] + "..." for r in result['context_used']] if show_context else None
                        )
                        
                        # Display response
                        st.markdown(formatted_response)
                        
                        # Add to history
                        st.session_state.chat_history.append({
                            'role': 'assistant',
                            'content': formatted_response,
                            'metadata': {
                                'confidence': result['confidence'],
                                'sources': result['sources'],
                                'context_snippets': [r['text'][:300] + "..." for r in result['context_used']]
                            }
                        })
                        
                    except Exception as e:
                        error_msg = f"❌ Error generating response: {str(e)}"
                        st.error(error_msg)
                        logger.error(f"Query error: {e}")

with tab2:
    st.markdown("""
    ## 📖 About RAG Thesis Assistant
    
    This application uses **Retrieval-Augmented Generation (RAG)** to answer questions 
    about your research papers with proper citations.
    
    ### ✨ Key Features:
    
    - **📄 PDF Processing**: Extracts text, images, and formulas from research papers
    - **🔍 Semantic Search**: Finds relevant information using AI embeddings
    - **🤖 Grounded Responses**: Answers ONLY from your uploaded papers (no hallucination)
    - **📚 Proper Citations**: Every answer includes source references (PDF name + page number)
    - **⚡ GPU Acceleration**: Optimized for NVIDIA GPUs (4GB VRAM compatible)
    
    ### 🎯 How It Works:
    
    1. **Upload** your research papers (PDF format)
    2. **Index** them (extracts and stores content in vector database)
    3. **Ask** questions in natural language
    4. **Get** accurate answers with citations
    
    ### 🚫 What It DOESN'T Do:
    
    - Generate answers from general knowledge
    - Make assumptions beyond the provided papers
    - Provide information not in your uploaded documents
    
    ### 🔒 Privacy:
    
    - All processing happens **locally** on your machine
    - No data sent to external servers
    - Your research papers remain private
    
    ### 📊 System Requirements:
    
    - **OS**: Windows 10/11
    - **GPU**: NVIDIA GPU with 4GB+ VRAM (GTX 1650 or better)
    - **RAM**: 8GB+ (16GB recommended)
    - **Storage**: 20GB free space
    
    ### 📝 Citation Format:
    
    All answers include citations in this format:
    ```
    [Source: paper_name.pdf, Page X]
    ```
    
    ### 💡 Tips for Best Results:
    
    - Upload high-quality PDFs (not scanned images)
    - Ask specific questions about your papers
    - Use technical terms from your field
    - If answer is unclear, try rephrasing the question
    
    ### 🐛 Troubleshooting:
    
    - **No answer found**: Try lowering the relevance threshold in settings
    - **Slow responses**: Reduce number of sources to retrieve
    - **GPU memory error**: Restart the application
    
    ---
    
    **Version**: 1.0.0  
    **Created with**: Python, PyTorch, LangChain, Streamlit
    """)

with tab3:
    st.subheader("🔧 Advanced Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🗄️ Database Management")
        
        if st.button("📊 Show Database Stats"):
            stats = st.session_state.vector_store.get_stats()
            st.json(stats)
        
        if st.button("🗑️ Clear All Data", type="secondary"):
            if st.checkbox("⚠️ I understand this will delete all indexed papers"):
                # Clear vector store
                st.session_state.vector_store.collection.delete()
                st.session_state.indexed_pdfs = []
                st.session_state.chat_history = []
                st.success("✅ All data cleared!")
                st.rerun()
    
    with col2:
        st.markdown("### 💾 Export Options")
        
        if st.session_state.chat_history:
            # Export chat history
            chat_text = "\n\n".join([
                f"{'USER' if msg['role'] == 'user' else 'ASSISTANT'}: {msg['content']}"
                for msg in st.session_state.chat_history
            ])
            
            st.download_button(
                label="📥 Download Chat History",
                data=chat_text,
                file_name="chat_history.txt",
                mime="text/plain"
            )
        else:
            st.info("No chat history to export")
    
    st.divider()
    
    st.markdown("### 🧪 Test Query")
    
    test_query = st.text_input("Enter a test query:")
    
    if st.button("🔍 Run Test Query"):
        if test_query:
            with st.spinner("Processing..."):
                result = st.session_state.llm.query(test_query, top_k=top_k, min_relevance=min_relevance)
                
                st.markdown("**Result:**")
                st.json({
                    'has_answer': result['has_answer'],
                    'confidence': result['confidence'],
                    'num_sources': len(result['sources']),
                    'sources': result['sources']
                })
                
                st.markdown("**Answer:**")
                st.markdown(result['answer'])

# Footer

st.divider()
st.markdown(
    '<p style="text-align: center; color: #999; font-size: 0.9rem;">'
    '📚 RAG Thesis Assistant | Built with ❤️ for researchers'
    '</p>',
    unsafe_allow_html=True
)