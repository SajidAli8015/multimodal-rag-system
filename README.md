# Multilingual & Multimodal RAG System

A production-ready Retrieval-Augmented Generation (RAG) system supporting English and Arabic languages with document processing capabilities.

## 🎯 Features

- ✅ **Multilingual**: English and Arabic support with cultural awareness
- ✅ **Multimodal**: Process text, documents (PDF, DOCX, PPTX, HTML, CSV, XLSX, Markdown)
- ✅ **Advanced Chunking**: 4 strategies (structural, legal, recursive, fixed-size)
- ✅ **Smart Retrieval**: Semantic search with ChromaDB vector store
- ✅ **Grounded Answers**: Citations with source references
- ✅ **REST API**: FastAPI backend with 6 endpoints
- ✅ **Web UI**: Gradio frontend with chat and document management

## 🚀 Quick Start

### 1. Setup Environment (2 minutes)

```bash
# Create conda environment
conda create -n RAG python=3.10 -y
conda activate RAG

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Key (1 minute)

```bash
# Copy example config
cp .env.example .env
```

Edit `.env` and add your Gemini API key:
```bash
GEMINI_API_KEY=your_actual_key_here
```

Get your API key at: https://makersuite.google.com/app/apikey

### 3. Run the System (1 minute)

#### Option A: Full Stack (Backend + Frontend)
```bash
python run_all.py
```
- Backend: http://localhost:8000
- Frontend: http://localhost:7860
- API Docs: http://localhost:8000/docs

#### Option B: Separate Servers
```bash
# Terminal 1: Backend
python run_backend.py

# Terminal 2: Frontend
python run_frontend.py
```

#### Option C: Python API Only
```python
from src.rag_system import MultilingualRAG

# Initialize
rag = MultilingualRAG()

# Ingest documents
rag.ingest_document("path/to/document.pdf")

# Query
response = rag.query("What are the main points?", language="Auto", top_k=3)
print(response["answer"])
print(response["citations"])
```

## 📋 System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Frontend (Gradio)                     │
│           Chat | Upload Documents | Manage               │
└──────────────────────┬──────────────────────────────────┘
                       │ HTTP
┌──────────────────────▼──────────────────────────────────┐
│                  Backend (FastAPI)                       │
│  /query | /upload | /documents | /health | /delete      │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│                   RAG Core System                        │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐             │
│  │ Docling  │→ │ Chunking │→ │ E5-Large │             │
│  │ Parser   │  │ Strategy │  │ Embedder │             │
│  └──────────┘  └──────────┘  └──────────┘             │
│                       │                                  │
│                       ▼                                  │
│  ┌────────────────────────────────────────────────┐    │
│  │        ChromaDB Vector Store                   │    │
│  │        (Persistent Storage)                    │    │
│  └────────────────────────────────────────────────┘    │
│                       │                                  │
│                       ▼                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐             │
│  │ Semantic │→ │  Gemini  │→ │ Response │             │
│  │ Retrieval│  │ 2.5 Flash│  │ + Citations│           │
│  └──────────┘  └──────────┘  └──────────┘             │
└─────────────────────────────────────────────────────────┘
```

## 🛠️ Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Document Parser** | Docling 2.72.0 | Unified PDF/DOCX/PPTX/HTML/CSV/XLSX/MD parsing |
| **Chunking** | 4 Strategies | Fixed-size, Structural, Recursive, Legal |
| **Embeddings** | intfloat/multilingual-e5-large | 1024-dim multilingual embeddings (93 languages) |
| **Vector Store** | ChromaDB 0.4.22 | Persistent vector storage |
| **LLM** | Google Gemini 2.5 Flash | Answer generation |
| **Backend** | FastAPI | REST API server |
| **Frontend** | Gradio 6.0+ | Web UI with chat interface |
| **Config** | Pydantic Settings | Environment-based configuration |

## ⚙️ Configuration

All settings are configurable via `.env`:

```bash
# API Configuration
GEMINI_API_KEY=your_key_here

# Embedding Model
EMBEDDING_MODEL=intfloat/multilingual-e5-large
EMBEDDING_DEVICE=cpu  # Options: cpu, cuda, mps

# Chunking Strategy
CHUNKING_STRATEGY=structural  # Options: structural, legal, recursive, fixed_size
CHUNK_SIZE=1500
CHUNK_OVERLAP=250

# Vector Store
VECTOR_STORE_TYPE=chromadb
VECTOR_STORE_PATH=./data/vector_store

# Retrieval
TOP_K_RESULTS=5
SIMILARITY_THRESHOLD=0.7

# Generation
MAX_OUTPUT_TOKENS=1024
TEMPERATURE=0.3

# Logging
LOG_LEVEL=INFO
LOG_FILE=./logs/rag_system.log
```

### Chunking Strategies

1. **`structural`** (Default) ⭐
   - Best for: Reports, manuals, technical docs
   - Preserves headings and section hierarchy
   - Intelligent splitting for large sections

2. **`legal`**
   - Best for: Legal documents, contracts, regulations
   - Detects articles, clauses, sections
   - Preserves cross-references

3. **`recursive`**
   - Best for: Mixed content with nested structure
   - Hierarchical separators
   - Falls back gracefully

4. **`fixed_size`**
   - Best for: Simple text, chat logs
   - Sentence-boundary aware
   - Fast and predictable

## 📚 API Reference

### REST API Endpoints

#### POST `/query`
Query the RAG system
```json
{
  "question": "What is artificial intelligence?",
  "language": "Auto",
  "top_k": 3
}
```

#### POST `/documents/upload`
Upload a document
```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@document.pdf"
```

#### GET `/documents`
List all ingested documents
```json
{
  "documents": [
    {
      "id": "doc1_chunk_0",
      "filename": "document.pdf",
      "page": 1,
      "chunk_index": 0
    }
  ],
  "total": 15
}
```

#### DELETE `/documents/{doc_id}`
Delete a document by ID

#### GET `/health`
System health check

### Python API

```python
from src.rag_system import MultilingualRAG

rag = MultilingualRAG()

# Ingest single document
num_chunks = rag.ingest_document("path/to/file.pdf")

# Ingest directory
stats = rag.ingest_directory("path/to/docs/", recursive=True)

# Query
response = rag.query(
    question="ما هي أهم النقاط؟",  # What are the key points?
    language="Auto",  # Auto-detect (or "English", "Arabic")
    top_k=3  # Number of chunks to retrieve
)

# Response structure
{
    "answer": "The main points are...",
    "citations": [
        {
            "source": "document.pdf",
            "page": 1,
            "text": "relevant excerpt..."
        }
    ]
}
```

## 📂 Project Structure

```
RAG/
├── src/
│   ├── rag_system.py                      # Core RAG orchestration
│   ├── ingestion/
│   │   └── document_loader_docling.py     # Docling integration
│   ├── preprocessing/
│   │   └── chunking_strategies.py         # 4 chunking strategies
│   ├── embeddings/
│   │   └── embedding_generator.py         # E5-Large embedder
│   ├── retrieval/
│   │   └── vector_store.py                # ChromaDB interface
│   ├── generation/
│   │   └── llm_generator.py               # Gemini integration
│   ├── api/
│   │   ├── main.py                        # FastAPI backend
│   │   └── models.py                      # Request/response models
│   └── frontend/
│       └── gradio_app.py                  # Gradio UI
├── config/
│   └── settings.py                        # Pydantic settings
├── data/
│   ├── documents/                         # Input documents
│   └── vector_store/                      # ChromaDB persistence
├── tests/
│   ├── test_chunking.py
│   ├── test_rag.py
│   └── test_api.py
├── run_backend.py                         # Backend runner
├── run_frontend.py                        # Frontend runner
├── run_all.py                             # Full stack runner
├── requirements.txt
├── .env                                   # Configuration (not in git)
├── .env.example                           # Example configuration
└── README.md                              # This file
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Test specific components
pytest tests/test_chunking.py -v
pytest tests/test_rag.py -v
pytest tests/test_api.py -v

# Test with coverage
pytest --cov=src tests/
```

## 🐛 Troubleshooting

### Frontend Examples Not Working
Fixed: Examples now properly integrated with ChatInterface using list format.

### Backend Connection Errors
- Ensure backend is running on port 8000
- Check `.env` has valid `GEMINI_API_KEY`
- Verify ChromaDB path is writable

### Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

### Memory Issues
- Reduce `CHUNK_SIZE` in `.env`
- Lower `TOP_K_RESULTS`
- Use `EMBEDDING_DEVICE=cpu` instead of `mps`

## 📊 Performance

| Operation | Time | Notes |
|-----------|------|-------|
| Document Ingestion | ~2-5s per page | Depends on complexity |
| Query Response | ~1-3s | Including retrieval + generation |
| Embedding Generation | ~0.5s per chunk | CPU, E5-Large |
| Vector Search | <100ms | ChromaDB, 1000 chunks |

## 🔒 Security Notes

- Never commit `.env` file with real API keys
- Use `.env.example` for templates
- Rotate API keys regularly
- Implement rate limiting in production
- Add authentication for public deployments

## 📈 Future Roadmap

- [ ] Image and chart processing (multimodal)
- [ ] OCR for scanned documents
- [ ] Advanced citation formatting
- [ ] Multiple LLM provider support
- [ ] Batch processing optimization
- [ ] Real-time document updates
- [ ] User authentication system

## 📝 License

MIT License - See LICENSE file for details

## 🤝 Contributing

Contributions welcome! Please ensure tests pass before submitting PRs.

## 📧 Support

For issues and questions, please open a GitHub issue or contact the development team.

---

**Version**: 1.0.0  
**Last Updated**: February 2026  
**Status**: Production Ready ✅
