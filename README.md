# Multilingual & Multimodal RAG System

A production-ready Retrieval-Augmented Generation (RAG) system supporting English and Arabic languages with multimodal capabilities (text, documents, images).

## 🎯 Project Overview

This system implements a sophisticated RAG pipeline designed for multilingual content processing, with special focus on Arabic RTL script handling and cultural nuances.

## 📋 Phase 1: Core Multilingual RAG (Text & Tables)

### Current Features
- ✅ Ingest English and Arabic text content
- ✅ Normalize and chunk text and tables
- ✅ Generate multilingual embeddings (mmE5)
- ✅ Semantic retrieval with hybrid search
- ✅ Grounded answers with source references
- ✅ Gemini API integration for LLM

### Architecture

```
├── src/
│   ├── ingestion/          # Document parsing and loading
│   ├── preprocessing/      # Text normalization and chunking
│   ├── embeddings/         # Multilingual embedding generation
│   ├── retrieval/          # Semantic search and retrieval
│   ├── generation/         # Answer generation with citations
│   └── utils/              # Helper functions
├── config/                 # Configuration files
├── data/                   # Sample documents
└── tests/                  # Unit and integration tests
```

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Google Gemini API Key
- 8GB+ RAM

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Add your GEMINI_API_KEY to .env
```

### Usage

```python
from src.rag_system import MultilingualRAG

# Initialize the RAG system
rag = MultilingualRAG()

# Add documents
rag.ingest_documents("path/to/documents")

# Query the system
response = rag.query(
    "ما هي أهم النقاط في الوثيقة؟",  # What are the key points in the document?
    language="ar"
)

print(response["answer"])
print(response["sources"])
```

## 🛠️ Technology Stack

| Component | Technology | Reason |
|-----------|-----------|---------|
| Document Parsing | Docling/Unstructured.io | Structural preservation |
| Embeddings | mmE5 | 93 languages including Arabic |
| Vector Store | Milvus/ChromaDB | Scalable multimodal storage |
| LLM | Gemini API | Initial deployment (→ local later) |
| OCR (Future) | Baseer | Lowest WER for Arabic |

## 📊 Future Phases

- **Phase 2**: Visual Content (Images & Charts)
- **Phase 3**: Advanced OCR & Layout Analysis
- **Phase 4**: Multimodal Generation

## 📝 License

MIT License

## 🤝 Contributing

Contributions welcome! Please read CONTRIBUTING.md first.
