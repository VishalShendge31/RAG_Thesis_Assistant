# 📚 RAG Thesis Assistant

A **Retrieval-Augmented Generation (RAG)** system designed for researchers to query their research papers with guaranteed grounded responses and proper citations.

![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
![CUDA](https://img.shields.io/badge/CUDA-12.1-green)
![License](https://img.shields.io/badge/license-MIT-blue)

---

## 🎯 Key Features

✅ **Grounded Responses Only** - Never hallucinates, answers strictly from your PDFs  
✅ **Proper Citations** - Every answer includes source references (PDF + page number)  
✅ **Multimodal Extraction** - Handles text, images, formulas, and tables  
✅ **GPU Optimized** - Runs on 4GB VRAM (GTX 1650 compatible)  
✅ **Privacy First** - 100% local processing, no external API calls  
✅ **Easy to Use** - Web interface (Streamlit) + CLI  

---

## 🖥️ System Requirements

| Component | Requirement |
|-----------|-------------|
| **OS** | Windows 10/11 |
| **GPU** | NVIDIA GPU with 4GB+ VRAM (GTX 1650 or better) |
| **RAM** | 8GB minimum (16GB recommended) |
| **Storage** | 20GB free space |
| **Python** | 3.10 or 3.11 (NOT 3.12) |
| **CUDA** | 12.1+ |

---

## 📦 Installation

### Step 1: Clone Repository

```bash
cd E:\
git clone https://github.com/yourusername/rag-thesis-assistant.git
cd rag-thesis-assistant


6.11 Create .gitignore
# Python

__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg
MANIFEST

# Virtual Environment

venv/
env/
ENV/
.venv

# IDEs

.vscode/
.idea/
*.swp
*.swo
*~
.DS_Store

# Project specific

data/raw_pdfs/*.pdf
data/processed/
data/chroma_db/
models/llm/*.gguf
models/llm/*.bin
models/embedding/
logs/
*.log

# Keep directory structure

!data/raw_pdfs/.gitkeep
!data/processed/.gitkeep
!data/chroma_db/.gitkeep
!models/llm/.gitkeep
!models/embedding/.gitkeep
!logs/.gitkeep

# Jupyter Notebooks

.ipynb_checkpoints/
*.ipynb_checkpoints

# Environment variables

.env
.env.local

# Cache

.cache/
*.cache

# Temporary files

*.tmp
*.temp
temp/
tmp/

# OS

Thumbs.db
6.12 Create .gitkeep files for empty directories
# Create .gitkeep files to preserve directory structure

touch data/raw_pdfs/.gitkeep
touch data/processed/.gitkeep
touch data/chroma_db/.gitkeep
touch models/llm/.gitkeep
touch models/embedding/.gitkeep
touch logs/.gitkeep
6.13 Create README.md
# 📚 RAG Thesis Assistant

A **Retrieval-Augmented Generation (RAG)** system designed for researchers to query their research papers with guaranteed grounded responses and proper citations.

![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
![CUDA](https://img.shields.io/badge/CUDA-12.1-green)
![License](https://img.shields.io/badge/license-MIT-blue)

---

## 🎯 Key Features

✅ **Grounded Responses Only** - Never hallucinates, answers strictly from your PDFs  
✅ **Proper Citations** - Every answer includes source references (PDF + page number)  
✅ **Multimodal Extraction** - Handles text, images, formulas, and tables  
✅ **GPU Optimized** - Runs on 4GB VRAM (GTX 1650 compatible)  
✅ **Privacy First** - 100% local processing, no external API calls  
✅ **Easy to Use** - Web interface (Streamlit) + CLI  

---

## 🖥️ System Requirements

| Component | Requirement |
|-----------|-------------|
| **OS** | Windows 10/11 |
| **GPU** | NVIDIA GPU with 4GB+ VRAM (GTX 1650 or better) |
| **RAM** | 8GB minimum (16GB recommended) |
| **Storage** | 20GB free space |
| **Python** | 3.10 or 3.11 (NOT 3.12) |
| **CUDA** | 12.1+ |

---

## 📦 Installation

### Step 1: Clone Repository

```bash
cd E:\
git clone https://github.com/yourusername/rag-thesis-assistant.git
cd rag-thesis-assistant
Or download and extract ZIP.

Step 2: Create Virtual Environment
python -m venv venv
venv\Scripts\activate
You should see (venv) in your terminal.

Step 3: Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
Verify installation:

python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
Expected output:

PyTorch: 2.1.2+cu121
CUDA: True
Step 4: Install Dependencies
pip install -r requirements.txt
This will take 10-15 minutes.

Step 5: Install llama-cpp-python with CUDA
set CMAKE_ARGS=-DLLAMA_CUBLAS=on
set FORCE_CMAKE=1
pip install llama-cpp-python --force-reinstall --no-cache-dir
Step 6: Download LLM Model
Option A: Using Hugging Face CLI (Recommended)

pip install huggingface-hub[cli]
huggingface-cli download TheBloke/Llama-2-7B-Chat-GGUF llama-2-7b-chat.Q4_K_M.gguf --local-dir models/llm
Option B: Manual Download

Visit: TheBloke/Llama-2-7B-Chat-GGUF
Download llama-2-7b-chat.Q4_K_M.gguf (~4.1GB)
Place in models/llm/ folder
Step 7: Configure Environment
Copy .env.example to .env:

copy .env.example .env
Edit .env and update LLM_MODEL_PATH if needed:

LLM_MODEL_PATH=./models/llm/llama-2-7b-chat.Q4_K_M.gguf
🚀 Quick Start
Web Interface (Recommended)
streamlit run app.py
Open browser to: http://localhost:8501

Steps:

Upload PDFs via sidebar
Click "Process & Index Papers"
Ask questions in chat interface
Get answers with citations!
Command-Line Interface
Index a PDF:

python cli.py index path/to/paper.pdf
Query the system:

python cli.py query "What is the main contribution?"
Interactive mode:

python cli.py interactive
Show statistics:

python cli.py stats
📖 Usage Examples
Example 1: Indexing Papers
### Index multiple papers

python cli.py index data/raw_pdfs/attention_is_all_you_need.pdf
python cli.py index data/raw_pdfs/bert_paper.pdf
python cli.py index data/raw_pdfs/gpt3_paper.pdf
Example 2: Asking Questions
Question with answer in papers:

Q: What is the transformer architecture?

A: The Transformer is a model architecture that relies entirely on 
self-attention mechanisms to compute representations of its input and 
output without using recurrence or convolutions [Source: attention_is_all_you_need.pdf, Page 3].

📚 References

1. attention_is_all_you_need.pdf - p. 3, p. 5
Question NOT in papers:

Q: What is quantum computing?

A: I don't have this information in the uploaded papers.
🏗️ Project Structure
RAG_Thesis_Assistant/
├── data/
│   ├── raw_pdfs/              # Upload PDFs here
│   ├── processed/             # Extracted content
│   └── chroma_db/             # Vector database
├── models/
│   ├── llm/                   # LLM models
│   └── embedding/             # Embedding models
├── src/
│   ├── config.py              # Configuration
│   ├── document_processor.py  # PDF processing
│   ├── embeddings.py          # Embedding generation
│   ├── vector_store.py        # Vector database
│   ├── retriever.py           # Context retrieval
│   ├── llm_interface.py       # LLM interaction
│   ├── citation_manager.py    # Citation handling
│   └── utils.py               # Utilities
├── logs/                      # Application logs
├── app.py                     # Streamlit web app
├── cli.py                     # Command-line interface
├── requirements.txt           # Dependencies
├── setup.py                   # Installation script
└── README.md                  # This file
⚙️ Configuration
Edit .env to customize settings:

### LLM Settings

LLM_CONTEXT_LENGTH=4096        # Context window size
LLM_GPU_LAYERS=20              # GPU layers (increase for better GPU utilization)
LLM_TEMPERATURE=0.1            # Lower = more factual
LLM_MAX_TOKENS=512             # Maximum response length

### Retrieval Settings

CHUNK_SIZE=512                 # Text chunk size
CHUNK_OVERLAP=50               # Overlap between chunks
RETRIEVAL_TOP_K=5              # Number of chunks to retrieve
MIN_RELEVANCE_SCORE=0.65       # Minimum similarity threshold
🎛️ Advanced Features
Batch Processing
Process multiple PDFs at once:

from pathlib import Path
from src.document_processor import process_and_save_pdf
from src.vector_store import get_vector_store

vector_store = get_vector_store()

for pdf_path in Path('data/raw_pdfs').glob('*.pdf'):
    print(f"Processing {pdf_path.name}...")
    chunks = process_and_save_pdf(pdf_path)
    vector_store.add_chunks(chunks)
    print(f"✅ Indexed {pdf_path.name}")
Custom Prompt Templates
Edit src/llm_interface.py to customize the prompt template:

GROUNDED_PROMPT_TEMPLATE = """
Your custom instructions here...
"""
Export Features
Export chat history:

From web interface: Advanced tab → Download Chat History

Export answers programmatically:

from src.citation_manager import CitationManager

cm = CitationManager()
formatted = cm.format_response_with_citations(
    answer=result['answer'],
    sources=result['sources'],
    confidence=result['confidence']
)

with open('answer.md', 'w') as f:
    f.write(formatted)
🐛 Troubleshooting
Issue: CUDA Out of Memory
Solution:

Reduce LLM_GPU_LAYERS in .env: LLM_GPU_LAYERS=10
Close other GPU-intensive applications
Reduce RETRIEVAL_TOP_K: RETRIEVAL_TOP_K=3
Issue: No answers found
Solutions:

Lower relevance threshold: MIN_RELEVANCE_SCORE=0.5
Check if PDFs are properly indexed: python cli.py stats
Verify PDF quality (not scanned images)
Issue: Slow responses
Solutions:

Reduce context length: LLM_CONTEXT_LENGTH=2048
Use fewer retrieval results: RETRIEVAL_TOP_K=3
Increase GPU layers: LLM_GPU_LAYERS=30
Issue: Import errors
Solution:

### Reinstall dependencies

pip install -r requirements.txt --force-reinstall
Issue: LLM model not found
Solution:

Check model path in .env:

### List files in models/llm

dir models\llm
Update .env:

LLM_MODEL_PATH=./models/llm/your-model-name.gguf
📊 Performance Optimization
For 4GB VRAM (GTX 1650):
LLM_GPU_LAYERS=20
LLM_CONTEXT_LENGTH=2048
RETRIEVAL_TOP_K=3
BATCH_SIZE=2
For 6GB+ VRAM:
LLM_GPU_LAYERS=32
LLM_CONTEXT_LENGTH=4096
RETRIEVAL_TOP_K=5
BATCH_SIZE=4
For 8GB+ VRAM:
LLM_GPU_LAYERS=40
LLM_CONTEXT_LENGTH=4096
RETRIEVAL_TOP_K=7
BATCH_SIZE=8
🧪 Testing
Run tests:

### Test document processor

python -m src.document_processor

### Test embeddings

python -m src.embeddings

### Test vector store

python -m src.vector_store

### Test full pipeline

python -m src.llm_interface
📝 Citation Format
All answers follow this citation format:

[Source: paper_name.pdf, Page X]
Example:

The transformer uses multi-head attention [Source: attention.pdf, Page 3].
Bibliography format:

📚 References

1. attention_is_all_you_need.pdf - p. 3, p. 5, p. 7
2. bert_paper.pdf - p. 2, p. 4
🔒 Privacy & Security
✅ 100% Local Processing - No external API calls
✅ No Data Transmission - Everything stays on your machine
✅ No Telemetry - ChromaDB telemetry disabled
✅ Secure Storage - Papers stored locally
🤝 Contributing
Contributions welcome! Please:

Fork the repository
Create a feature branch
Make your changes
Submit a pull request
📄 License
MIT License - see LICENSE file for details.

🙏 Acknowledgments
Built with:

PyTorch
Transformers
LangChain
ChromaDB
Streamlit
llama.cpp
Special thanks to:

TheBloke for quantized models
Meta for Llama models
The open-source AI community
📧 Contact
For issues and questions:

Open an issue on GitHub
Email: your.email@example.com
🗺️ Roadmap
Future features:

 Support for more file formats (DOCX, TXT, HTML)
 Multi-language support
 Better formula understanding
 Citation graph visualization
 Automatic literature review generation
 Cross-reference detection
 API endpoint for integration
⭐ Star History
If this project helps your research, please ⭐ star it on GitHub!

Happy Researching! 📚✨

---

##### 6.14 Create `INSTALL.md` (Detailed Installation Guide)

```markdown

# 🔧 Detailed Installation Guide

Complete step-by-step installation guide for RAG Thesis Assistant.

---

## Prerequisites Checklist

Before starting, ensure you have:

- [ ] Windows 10 or Windows 11
- [ ] NVIDIA GPU (4GB+ VRAM)
- [ ] NVIDIA drivers installed (check with `nvidia-smi`)
- [ ] 20GB free disk space
- [ ] Stable internet connection (for downloads)

---

## Step-by-Step Installation

### 1️⃣ Check Python Version

Open PowerShell and run:

```powershell
python --version
Expected output: Python 3.10.x or Python 3.11.x

❌ If you have Python 3.12 or Python 3.9:

You need to install Python 3.10 or 3.11:

Go to https://www.python.org/downloads/
Download Python 3.11.x (latest 3.11 version)
Run installer
✅ Check "Add Python to PATH"
Click "Install Now"
2️⃣ Verify NVIDIA GPU
nvidia-smi
Check:

✅ CUDA Version: Should be 12.x
✅ GPU Memory: Should show 4096MiB or more
✅ Driver Version: Should be recent (500+)
❌ If command not found:

Install/update NVIDIA drivers:

Go to https://www.nvidia.com/Download/index.aspx
Select your GPU model
Download and install latest Game Ready Driver
3️⃣ Create Project Directory
### Navigate to your preferred location

cd E:\

### Create project directory

mkdir RAG_Thesis_Assistant
cd RAG_Thesis_Assistant
4️⃣ Download Project Files
Option A: Git Clone (Recommended)

git clone https://github.com/yourusername/rag-thesis-assistant.git .
Option B: Manual Download

Download ZIP from GitHub
Extract to E:\RAG_Thesis_Assistant
5️⃣ Create Virtual Environment
### Create virtual environment

python -m venv venv

### Activate it

venv\Scripts\activate
You should see (venv) at the start of your prompt:

(venv) PS E:\RAG_Thesis_Assistant>
💡 Tip: Always activate the virtual environment before running the project.

6️⃣ Upgrade pip
python -m pip install --upgrade pip
7️⃣ Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
⏱️ This will take 5-10 minutes.

Verify installation:

python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA Available:', torch.cuda.is_available()); print('CUDA Version:', torch.version.cuda)"
Expected output:

PyTorch: 2.1.2+cu121
CUDA Available: True
CUDA Version: 12.1
❌ If CUDA Available: False

Check NVIDIA drivers: nvidia-smi
Reinstall PyTorch with CUDA
Restart computer
8️⃣ Install Core Dependencies
pip install -r requirements.txt
⏱️ This will take 10-15 minutes.

If you get errors:

### Try installing one by one

pip install transformers
pip install accelerate
pip install bitsandbytes
pip install sentence-transformers
pip install chromadb
pip install pymupdf
pip install streamlit

### ... etc
9️⃣ Install llama-cpp-python with CUDA Support
### Set environment variables for CUDA support

$env:CMAKE_ARGS="-DLLAMA_CUBLAS=on"
$env:FORCE_CMAKE=1

### Install

pip install llama-cpp-python --force-reinstall --no-cache-dir
⏱️ This will take 5-10 minutes and will compile from source.

Expected output: Should see "Building wheel" and "Successfully installed llama-cpp-python"

❌ If compilation fails:

Install Visual Studio Build Tools:

Download: https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022
Install "Desktop development with C++"
Restart and try again
🔟 Download LLM Model
Create models directory:

mkdir models\llm
Option A: Hugging Face CLI (Recommended)

### Install HF CLI

pip install huggingface-hub[cli]

### Download model

huggingface-cli download TheBloke/Llama-2-7B-Chat-GGUF llama-2-7b-chat.Q4_K_M.gguf --local-dir models/llm
⏱️ Downloads ~4.1GB (10-20 minutes depending on internet speed)

Option B: Manual Download

Visit: https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF/tree/main
Click llama-2-7b-chat.Q4_K_M.gguf
Download to models\llm\
Alternative Models (if Llama-2 doesn't work):

Mistral-7B: TheBloke/Mistral-7B-Instruct-v0.2-GGUF/mistral-7b-instruct-v0.2.Q4_K_M.gguf
Zephyr-7B: TheBloke/zephyr-7B-beta-GGUF/zephyr-7b-beta.Q4_K_M.gguf
1️⃣1️⃣ Configure Environment
Copy example environment file:

copy .env.example .env
Edit .env file and verify/update paths:

LLM_MODEL_PATH=./models/llm/llama-2-7b-chat.Q4_K_M.gguf
If you downloaded a different model, update the filename.

1️⃣2️⃣ Create Directory Structure
### Create necessary directories

mkdir data\raw_pdfs
mkdir data\processed\chunks
mkdir data\processed\images
mkdir data\processed\formulas
mkdir data\processed\metadata
mkdir logs
1️⃣3️⃣ Test Installation
Test imports:

python -c "from src.config import config; print('✅ Config loaded')"
python -c "from src.embeddings import get_embedding_model; print('✅ Embeddings working')"
python -c "from src.vector_store import get_vector_store; print('✅ Vector store working')"
All should print "✅" messages.

Test LLM loading:

python -c "from src.llm_interface import get_llm_interface; print('✅ LLM loaded successfully')"
⏱️ This will take 30-60 seconds on first run.

1️⃣4️⃣ Run the Application
Start web interface:

streamlit run app.py
⏱️ First run takes longer as models are loaded.

Expected output:

You can now view your Streamlit app in your browser.

Local URL: http://localhost:8501
Network URL: http://192.168.x.x:8501
Open http://localhost:8501 in your browser.

✅ Verification Checklist
After installation, verify:

 Virtual environment activates correctly
 PyTorch recognizes CUDA
 nvidia-smi shows GPU usage when running
 Web interface loads successfully
 Can upload and index a PDF
 Can query and get responses
🐛 Common Issues
Issue: "python: command not found"
Fix: Add Python to PATH or use full path:

C:\Users\YourName\AppData\Local\Programs\Python\Python311\python.exe
Issue: "CUDA not available"
Fix:

Check NVIDIA drivers: nvidia-smi
Reinstall PyTorch:
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
Issue: "ModuleNotFoundError"
Fix:

### Make sure virtual environment is activated

venv\Scripts\activate

### Reinstall requirements

pip install -r requirements.txt
Issue: "llama-cpp-python compilation failed"
Fix:

Install Visual Studio Build Tools:

https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022
Select "Desktop development with C++"
Restart computer
Try installation again
Alternative: Use CPU-only version:

pip install llama-cpp-python
Then set in .env:

LLM_GPU_LAYERS=0
Issue: Out of Memory errors
Fix: Adjust settings in .env:

LLM_GPU_LAYERS=10  # Reduce from 20
LLM_CONTEXT_LENGTH=2048  # Reduce from 4096
RETRIEVAL_TOP_K=3  # Reduce from 5
📞 Getting Help
If issues persist:

Check logs in logs/ directory
Open an issue on GitHub with:
Error message
Your system specs
Steps to reproduce
Include output of:
python --version
nvidia-smi
pip list
🎉 Success!
If you've completed all steps:

Place a research paper PDF in data/raw_pdfs/
Run the app: streamlit run app.py
Upload and index the PDF
Ask questions!
Enjoy your RAG Thesis Assistant! 📚✨