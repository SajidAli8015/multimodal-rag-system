# Multilingual & Multimodal RAG System

A production-ready Retrieval-Augmented Generation (RAG) system with advanced multimodal capabilities, supporting English and Arabic languages with intelligent document and image processing.

## 🎯 Features

### Core Capabilities
- ✅ **Multilingual Support**: English and Arabic with cultural awareness
- ✅ **Document Processing**: PDF, DOCX, PPTX, HTML, CSV, XLSX, Markdown
- ✅ **🖼️ Image Understanding (NEW!)**: Gemini Vision for OCR and visual analysis
  - 🔍 Automatic image extraction from PDFs (PyMuPDF + Docling)
  - 📊 Chart, diagram, and table recognition
  - 📝 OCR text extraction from images
  - 🎨 Detailed visual descriptions
  - 🔎 Searchable image content with semantic retrieval
- ✅ **Advanced Chunking**: 4 strategies (structural, legal, recursive, fixed-size)
- ✅ **Smart Retrieval**: Hybrid semantic + keyword search with ChromaDB
- ✅ **Grounded Answers**: Citations with source references and relevance scores

### Document Intelligence
- ✅ **Metadata Extraction**: Auto-extracts citations, figures, tables, sections
- ✅ **Structural Queries**: Answer "how many pages/citations/tables" questions
- ✅ **Collapsible Citations**: Expandable source references with excerpts
- ✅ **Context-Aware Chunking**: Preserves document structure and semantics

### User Experience
- ✅ **💬 Chat Sessions**: Persistent conversation management with memory
  - 💾 Save and load chat sessions
  - 🔄 Conversation memory and context awareness
  - 📚 Session history across restarts
  - 🎨 ChatGPT-like interface
- ✅ **WebSocket Streaming**: Real-time response streaming
- ✅ **REST API**: FastAPI backend with 12+ endpoints
- ✅ **Modern Web UI**: Gradio frontend with chat and document management
- ✅ **Backend-First Architecture**: Proper client-server separation

## 🚀 Quick Start

### 1. Setup Environment (2 minutes)

```bash
# Create conda environment
conda create -n RAG python=3.10 -y
conda activate RAG

# Install dependencies
pip install -r requirements.txt

# Optional: Install PyMuPDF for image extraction (recommended)
pip install pymupdf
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

#### Option A: Full Stack (Backend + Frontend) - Recommended
```bash
python run_all.py
```
- Backend API: http://localhost:8000
- Frontend UI: http://localhost:7860
- API Documentation: http://localhost:8000/docs
- WebSocket endpoint: ws://localhost:8000/ws/query

#### Option B: Separate Servers (For Development)
```bash
# Terminal 1: Backend
python run_backend.py

# Terminal 2: Frontend
python run_frontend.py
```

#### Option C: Python API Only (For Integration)
```python
from src.rag_system import MultilingualRAG

# Initialize with image processing enabled
rag = MultilingualRAG(
    process_images=True,  # Enable Gemini Vision
    chunking_strategy="structural"
)

# Ingest documents (with image processing)
num_chunks, num_images = rag.ingest_document("path/to/document.pdf")
print(f"Created {num_chunks} chunks, processed {num_images} images")

# Query
response = rag.query("What are the main points?", language="Auto", top_k=10)
print(response["answer"])
print(response["citations"])
```

## 📋 System Architecture

**Important**: Frontend requires backend to function. It makes HTTP/WebSocket API calls rather than directly instantiating RAG components. This ensures single source of truth and proper separation of concerns.

```
┌─────────────────────────────────────────────────────────────────┐
│                    Frontend (Gradio 4.44)                       │
│     Chat Sessions | Query | Upload | Manage Documents           │
└────────────────────┬──────────────────────────────┬─────────────┘
                     │ HTTP (REST)                  │ WebSocket
                     │                              │ (Streaming)
┌────────────────────▼──────────────────────────────▼─────────────┐
│                  Backend (FastAPI)                               │
│  /query | /ws/query | /upload | /sessions | /documents          │
└────────────────────┬─────────────────────────────────────────────┘
                     │
┌────────────────────▼─────────────────────────────────────────────┐
│                   RAG Core System                                │
│  ┌──────────┐  ┌──────────┐  ┌─────────────┐  ┌──────────┐    │
│  │ Docling  │  │ PyMuPDF  │  │   Gemini    │  │ E5-Large │    │
│  │ Parser   │→ │ Images   │→ │   Vision    │→ │ Embedder │    │
│  └──────────┘  └──────────┘  └─────────────┘  └──────────┘    │
│       │              │              │                │           │
│       └──────────────┴──────────────┴────────────────┘           │
│                            ▼                                     │
│                   Text + Image Chunks                            │
│                            │                                     │
│                            ▼                                     │
│  ┌──────────────────────────────────────────────────────┐       │
│  │        ChromaDB Vector Store (Persistent)            │       │
│  │  • Text chunks with metadata                         │       │
│  │  • Image chunks (OCR + descriptions)                 │       │
│  │  • Session history                                   │       │
│  └──────────────────────────────────────────────────────┘       │
│                            │                                     │
│                            ▼                                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │ Semantic │→ │  Hybrid  │→ │  Gemini  │→ │ Response │       │
│  │ Retrieval│  │  Search  │  │ 2.5 Flash│  │+Citations│       │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘       │
└──────────────────────────────────────────────────────────────────┘
```

## 🛠️ Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Document Parser** | Docling 2.72.0 | Unified PDF/DOCX/PPTX/HTML/CSV/XLSX/MD parsing |
| **Image Extraction (PDF)** | PyMuPDF (fitz) | Direct PDF binary image extraction |
| **Image Extraction (DOCX)** | python-docx | DOCX relationship-based extraction |
| **Image Extraction (PPTX)** | python-pptx | PPTX shape-based extraction |
| **Image Understanding** | Google Gemini 2.0 Flash | OCR, classification, visual descriptions |
| **Chunking** | 4 Strategies | Fixed-size, Structural, Recursive, Legal |
| **Embeddings** | intfloat/multilingual-e5-large | 1024-dim multilingual embeddings (93 languages) |
| **Vector Store** | ChromaDB 0.4.22 | Persistent vector storage with metadata filtering |
| **LLM** | Google Gemini 2.5 Flash | Answer generation with citations |
| **Backend** | FastAPI | REST API + WebSocket server |
| **Frontend** | Gradio 4.44.0 | Modern web UI with chat interface |
| **Sessions** | SQLite + ChromaDB | Persistent conversation storage |
| **Config** | Pydantic Settings | Environment-based configuration |

### Image Processing Pipeline
1. **Extract**: PyMuPDF extracts images from PDFs with page context
2. **Analyze**: Gemini Vision performs:
   - Text extraction (OCR)
   - Image classification (chart, diagram, table, etc.)
   - Detailed visual descriptions (4000+ characters)
3. **Embed**: E5-Large creates semantic embeddings
4. **Store**: ChromaDB indexes images as searchable chunks
5. **Retrieve**: Images surface in search results alongside text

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
RETRIEVAL_MODE=hybrid  # Options: semantic, hybrid
TOP_K_RESULTS=10  # Default chunks to retrieve (1-20 range in UI)
SIMILARITY_THRESHOLD=0.7

# Image Processing (NEW!)
PROCESS_IMAGES=true  # Enable/disable Gemini Vision for images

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

### Document Metadata Extraction

When uploading documents, the system automatically extracts and indexes comprehensive metadata:

**Structural Information:**
- Page count, word count, character count
- Section/article count, heading count
- Table count, figure/image count, list count
- Paragraph count and element type breakdown

**Academic/Research Metadata:**
- Citation count (e.g., [1], [2], [3])
- Reference count from bibliography
- Main sections/chapters (first 10)

**Special Metadata Chunk:**
Each document gets a dedicated metadata chunk with natural language descriptions, enabling queries like:
- "How many citations are in the QanoonLLM paper?"
- "What sections does the technical report have?"
- "How many pages is the contract?"
- "Does the document have tables or figures?"

The metadata is embedded and searchable just like content chunks, with semantic retrieval ensuring relevant metadata is surfaced when needed.

## �️ Multimodal Processing (NEW!)

The system now includes advanced image understanding capabilities powered by Google Gemini Vision:

### Features

**Image Extraction:**
- 🔄 **Multi-Format Support**: 
  - **PDFs**: PyMuPDF (direct binary extraction)
  - **DOCX**: python-docx (relationship-based extraction)
  - **PPTX**: python-pptx (shape-based extraction)
- 📄 **Supported Formats**: PDF, DOCX, PPTX, PPT, DOC
- 📍 **Context Preservation**: Captures surrounding text (pages for PDF, slides for PPTX)
- 🎯 **Location Tracking**: Page numbers (PDF) or slide numbers (PPTX)
- ⚡ **Reliable Extraction**: Bypasses Docling's broken image API

**Image Analysis:**
- 🤖 **OCR Text Extraction**: Reads all visible text from images
- 🏷️ **Automatic Classification**: Identifies image types (chart, diagram, table, scanned_text, photo, screenshot, illustration, map, etc.)
- 📝 **Visual Descriptions**: Generates detailed 4000+ character descriptions of visual content
- 🔍 **Semantic Search**: Images are embedded and searchable alongside text

**Query Support:**
Ask questions about visual content:
- "What charts are shown in the document?"
- "Describe the performance graphs"
- "What do the antenna diagrams illustrate?"
- "Extract data from the tables in the images"
- "What visualizations support the main findings?"

### Usage

**Enable in UI:**
```
✅ Process Images (OCR & Understanding)
```

**Enable via API:**
```bash
curl -X POST "http://localhost:8000/documents/upload?process_images=true" \
  -F "file=@document.pdf"
```

**Enable in Python:**
```python
rag = MultilingualRAG(process_images=True)
num_chunks, num_images = rag.ingest_document("document.pdf")
```

**Disable if needed:**
Set `PROCESS_IMAGES=false` in `.env` to skip image processing.

### Limitations

- **API Quota**: Gemini free tier allows ~20 images/day
- **Processing Time**: ~5-10 seconds per image
- **Quality**: Works best with clear, high-resolution images
- **Format Support**: PDF, DOCX/PPTX

### Example Output

When retrieving image chunks, citations show:
```
[IMAGE: CHART]

Text extracted from image:
Performance Metrics
Accuracy: 95.2%
Precision: 93.8%
...

Visual description:
This chart displays a bar graph comparing model performance metrics across
different configurations. The x-axis shows five different model variants...
```



### REST API Endpoints

#### Query Endpoints

**POST `/query`** - Standard query with citations
```json
{
  "question": "What visualizations are in the document?",
  "language": "Auto",
  "top_k": 10
}
```

**POST `/query/stream`** - Streaming query (Server-Sent Events)
```bash
curl -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Explain the charts", "language": "Auto", "top_k": 10}'
```

**WebSocket `/ws/query`** - Real-time streaming with session support
```javascript
const ws = new WebSocket('ws://localhost:8000/ws/query');
ws.send(JSON.stringify({
  question: "What images are in the paper?",
  language: "Auto",
  top_k: 10,
  session_id: "session_123"
}));
```

#### Document Management

**POST `/documents/upload`** - Upload document with options
```bash
curl -X POST "http://localhost:8000/documents/upload?chunking_strategy=structural&process_images=true" \
  -F "file=@document.pdf"
```
Response:
```json
{
  "filename": "document.pdf",
  "chunks_created": 45,
  "images_processed": 8,
  "status": "success"
}
```

**GET `/documents`** - List all ingested documents
```json
{
  "documents": [
    {
      "doc_id": "abc123",
      "filename": "research_paper.pdf",
      "file_type": ".pdf",
      "chunk_count": 45,
      "chunking_strategy": "structural",
      "upload_date": "2026-02-24T10:30:00"
    }
  ],
  "total_count": 3
}
```

**DELETE `/documents/{doc_id}`** - Delete specific document

**DELETE `/documents`** - Clear all documents

#### Session Management

**POST `/sessions`** - Create new chat session
```json
{
  "session_id": "optional_custom_id",
  "title": "Research Discussion"
}
```

**GET `/sessions`** - List all sessions
```json
{
  "sessions": [
    {
      "id": "session_123",
      "title": "Research Discussion",
      "created_at": "2026-02-24T10:00:00",
      "updated_at": "2026-02-24T11:30:00",
      "message_count": 8
    }
  ],
  "total": 3
}
```

**GET `/sessions/{session_id}`** - Get session with history

**DELETE `/sessions/{session_id}`** - Delete session

#### Health Check

**GET `/health`** - System health status
```json
{
  "status": "healthy",
  "vector_store": "connected",
  "indexed_documents": 15,
  "timestamp": "2026-02-24T12:00:00"
}
```

### Frontend Features

**Image Processing UI:**
- 🖼️ Checkbox to enable/disable image processing during upload
- ⏱️ Extended timeout (600 seconds) for image-heavy documents
- 📊 Status display showing number of images processed
- 🔍 Citations include image chunks with `[IMAGE: TYPE]` markers

**Collapsible Citations:**
- Main expandable section showing total source count
- Individual collapsible sections per source with:
  - Document name and page number
  - Relevance percentage
  - Text excerpts (up to 500 characters)
- Uses HTML `<details>` tags for native browser collapsing
- Set `sanitize_html=False` in Gradio Chatbot for proper rendering

**Backend Health Checks:**
- Frontend validates backend availability before each operation
- Clear error messages if backend is not running:
  ```
  ❌ Backend is not running!
  
  Please start the backend server first:
    python run_backend.py
  ```

**Default Settings:**
- Top K retrieval: 10 chunks (adjustable 1-20 via slider)
- Language: Auto-detect (English/Arabic)
- Image processing: Enabled by default
- All operations require active backend connection

**Chat Interface:**
- 💬 ChatGPT-style conversation interface
- 📚 Session management sidebar
- 🔄 Conversation history persistence
- ⚡ Real-time streaming responses via WebSocket

### Python API

```python
from src.rag_system import MultilingualRAG

# Initialize with image processing enabled
rag = MultilingualRAG(
    process_images=True,  # Enable Gemini Vision
    chunking_strategy="structural",
    use_hybrid_search=True
)

# Ingest single document with image processing
num_chunks, num_images = rag.ingest_document("path/to/file.pdf")
print(f"Created {num_chunks} chunks")
print(f"Processed {num_images} images")

# Ingest directory
num_chunks, num_images = rag.ingest_directory(
    "path/to/docs/", 
    recursive=True
)

# Query with customizable retrieval
response = rag.query(
    question="What visualizations are shown in the paper?",
    language="Auto",  # Auto-detect (or "English", "Arabic")
    top_k=10  # Number of chunks to retrieve (includes images)
)

# Response structure with image support
{
    "answer": "The document contains several charts showing...",
    "citations": [
        {
            "source": "document.pdf",
            "page": 5,
            "text": "[IMAGE: CHART]\n\nText extracted from image:\n...",
            "relevance_score": 0.89,
            "chunk_index": 12,
            "element_type": "image",
            "image_type": "chart"
        },
        {
            "source": "document.pdf",
            "page": 3,
            "text": "The methodology section discusses...",
            "relevance_score": 0.85,
            "chunk_index": 8,
            "element_type": "document"
        }
    ],
    "retrieved_chunks": 10,
    "session_id": "session_abc123"
}
```

## 📂 Project Structure

```
RAG/
├── src/
│   ├── rag_system.py                      # Core RAG orchestration
│   ├── ingestion/
│   │   ├── document_loader_docling.py     # Docling integration + image pipeline
│   │   ├── pymupdf_extractor.py           # PyMuPDF image extraction (NEW!)
│   │   └── image_processor.py             # Gemini Vision integration (NEW!)
│   ├── preprocessing/
│   │   └── chunking_strategies.py         # 4 chunking strategies
│   ├── embeddings/
│   │   └── embedding_generator.py         # E5-Large embedder
│   ├── retrieval/
│   │   ├── vector_store.py                # ChromaDB interface
│   │   └── retriever.py                   # Hybrid retrieval
│   ├── generation/
│   │   ├── llm_generator.py               # Gemini integration
│   │   └── answer_generator.py            # Answer generation with citations
│   ├── api/
│   │   ├── main.py                        # FastAPI backend (12+ endpoints)
│   │   ├── models.py                      # Request/response models
│   │   └── session_manager.py             # Chat session management (NEW!)
│   └── frontend/
│       └── gradio_app.py                  # Gradio UI with chat interface
├── config/
│   └── settings.py                        # Pydantic settings
├── data/
│   ├── documents/                         # Input documents
│   ├── vector_store/                      # ChromaDB persistence
│   ├── chat_sessions.db                   # SQLite session storage (NEW!)
│   └── debug/                             # Debug logs
├── tests/
│   ├── test_chunking.py
│   ├── test_rag.py
│   ├── test_api.py
│   └── test_multimodal.py                 # Image processing tests (NEW!)
├── run_backend.py                         # Backend runner
├── run_frontend.py                        # Frontend runner
├── run_all.py                             # Full stack runner
├── requirements.txt                       # Python dependencies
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

### Image Processing Issues
**Problem**: Images not being processed from PDFs
- Ensure `PROCESS_IMAGES=true` in `.env`
- Check Gemini API key is valid
- Verify PyMuPDF is installed: `pip install pymupdf`
- Check logs for image extraction messages

**Problem**: Gemini API quota exceeded
- Free tier: 20 requests/day limit
- Solution: Upgrade to paid tier or process fewer images
- System gracefully handles quota errors

### Frontend Examples Not Working
Fixed: Examples now properly integrated with ChatInterface using list format.

### Backend Connection Errors
- Ensure backend is running on port 8000
- Check `.env` has valid `GEMINI_API_KEY`
- Verify ChromaDB path is writable
- Test health endpoint: `curl http://localhost:8000/health`

### Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall

# Install PyMuPDF for image extraction
pip install pymupdf
```

### Memory Issues
- Reduce `CHUNK_SIZE` in `.env`
- Lower `TOP_K_RESULTS`
- Use `EMBEDDING_DEVICE=cpu` instead of `mps`
- Disable image processing: `PROCESS_IMAGES=false`

### Document Upload Timeouts
- Frontend timeout is 600 seconds (10 minutes)
- Large PDFs with many images may take longer
- Check backend logs for processing status
- Consider processing images in smaller batches

## 📊 Performance

| Operation | Time | Notes |
|-----------|------|-------|
| Document Ingestion (text only) | ~2-5s per page | Depends on complexity |
| Document Ingestion (with images) | ~5-15s per image | Gemini Vision processing |
| Query Response | ~1-3s | Including retrieval + generation |
| Streaming Response | ~100-500ms | First token via WebSocket |
| Embedding Generation | ~0.5s per chunk | CPU, E5-Large |
| Vector Search | <100ms | ChromaDB, 1000 chunks |
| Image Processing | ~5-10s per image | OCR + classification + description |

### Image Processing Benchmarks
- **Small PDF (5 images)**: ~30-60 seconds total
- **Medium PDF (20 images)**: ~2-4 minutes total  
- **Large PDF (50+ images)**: ~5-10 minutes total
- **Gemini API**: ~20 requests/day (free tier)

## 🔒 Security Notes

- Never commit `.env` file with real API keys
- Use `.env.example` for templates
- Rotate API keys regularly
- Implement rate limiting in production
- Add authentication for public deployments

## � Chat Sessions (NEW!)

The system now includes persistent chat session management:

### Features
- **💾 Persistent Storage**: Sessions saved to SQLite database
- **🔄 Conversation Memory**: LLM remembers previous questions and answers
- **📚 Session Management**: Create, load, and delete chat sessions
- **🎨 Modern UI**: ChatGPT-like interface with session sidebar
- **🔁 Survives Restarts**: Sessions persist across system restarts

### Quick Start
1. Click "➕ New Chat" to start a fresh conversation
2. Ask questions - the system remembers context
3. Load previous sessions from the dropdown
4. Sessions automatically save to `./data/chat_sessions.db`

### Documentation
- 📖 [Complete Chat Sessions Guide](docs/CHAT_SESSIONS.md)
- 🚀 [Quick Start Guide](docs/QUICK_START_SESSIONS.md)
- 📝 [Implementation Details](docs/IMPLEMENTATION_SUMMARY.md)

## 📈 Future Roadmap

- [x] Image and chart processing (multimodal) ✅ **v1.3.0**
- [x] OCR for images and scanned content ✅ **v1.3.0**
- [x] Chat session management with conversation memory ✅ **v1.2.0**
- [x] WebSocket streaming for real-time responses ✅ **v1.2.0**
- [ ] Video frame extraction and analysis
- [ ] Audio transcription and processing
- [ ] Advanced citation formatting (APA, MLA, Chicago)
- [ ] Multiple LLM provider support (OpenAI, Anthropic, Ollama)
- [ ] Batch processing optimization for large documents
- [ ] Real-time document updates and incremental indexing
- [ ] User authentication and multi-tenancy
- [ ] Advanced image analytics (plot data extraction)
- [ ] Cross-document visual similarity search

## 📝 License

MIT License - See LICENSE file for details

## 🤝 Contributing

Contributions welcome! Please ensure tests pass before submitting PRs.

## 📧 Support

For issues and questions, please open a GitHub issue or contact the development team.

---

**Version**: 1.3.0  
**Last Updated**: February 24, 2026  
**Status**: Production Ready ✅

**Recent Updates (v1.3.0):**
- 🎨 **Multimodal RAG**: Complete image understanding with Gemini Vision
- 📊 **Visual Analysis**: Chart, diagram, and table recognition
- 🔍 **Image OCR**: Text extraction from images and scanned content
- 📝 **Visual Descriptions**: Detailed 4000+ character descriptions
- 🖼️ **PyMuPDF Integration**: Direct PDF image extraction fallback
- 🔄 **Context-Aware Processing**: Page context passed to vision model
- 📈 **Improved Retrieval**: Images now part of semantic search (10-20 chunks)
- 🎯 **UI Enhancements**: Image processing toggle, status indicators

**Updates (v1.2.0):**
- ✨ **Chat Session Management**: Persistent conversations with memory
- ✨ **Conversation Context**: LLM remembers previous questions and answers
- ✨ **Modern UI**: ChatGPT-like session management interface
- ✨ **SQLite Persistence**: Sessions survive restarts
- ✨ **Session API**: Full REST API for session management
- ✨ **WebSocket Streaming**: Real-time response streaming

**Updates (v1.1.0):**
- ✨ Comprehensive document metadata extraction (citations, figures, tables, sections)
- ✨ Collapsible citations with relevance scores and excerpts
- ✨ Backend-first architecture (frontend requires backend)
- ✨ Enhanced semantic retrieval with metadata chunks
- ✨ Original filename preservation in uploaded documents
- 🔧 Increased default top_k from 3 to 10 for better coverage
- 🔧 Hybrid retrieval mode as default
- 🐛 Fixed Arabic language support (removed character normalization)
- 🐛 Fixed Docling element parsing with type safety checks
