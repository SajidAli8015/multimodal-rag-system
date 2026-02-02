# System Architecture

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    MULTILINGUAL RAG SYSTEM                       │
│                   (English + Arabic Support)                     │
└─────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                     PHASE 1: TEXT & TABLES                       │
│                                                                   │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │
│  │  Document   │  │    Text     │  │  Embedding  │            │
│  │  Ingestion  │─▶│ Processing  │─▶│ Generation  │            │
│  └─────────────┘  └─────────────┘  └─────────────┘            │
│         │                │                 │                     │
│         ▼                ▼                 ▼                     │
│  ┌─────────────────────────────────────────────┐               │
│  │           Vector Store (ChromaDB/FAISS)      │               │
│  └─────────────────────────────────────────────┘               │
│                          │                                       │
│                          ▼                                       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │
│  │   Semantic  │─▶│   Answer    │─▶│  Response   │            │
│  │  Retrieval  │  │ Generation  │  │  Formatter  │            │
│  └─────────────┘  └─────────────┘  └─────────────┘            │
└─────────────────────────────────────────────────────────────────┘
```

## Detailed Data Flow

```
USER QUERY
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 1. DOCUMENT INGESTION                                 │
│                                                        │
│   Input: PDF, DOCX, TXT, CSV, Excel                  │
│      │                                                 │
│      ├─▶ DocumentLoader                              │
│      │      │                                          │
│      │      ├─▶ Parse structure                       │
│      │      ├─▶ Extract text & tables                 │
│      │      ├─▶ Detect language (EN/AR)              │
│      │      └─▶ Extract metadata                      │
│      │                                                 │
│      ▼                                                 │
│   Documents[]                                         │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 2. TEXT PREPROCESSING                                 │
│                                                        │
│   For each document:                                  │
│      │                                                 │
│      ├─▶ TextNormalizer                              │
│      │      │                                          │
│      │      ├─▶ Clean whitespace                      │
│      │      ├─▶ Arabic: Remove diacritics            │
│      │      ├─▶ Arabic: Normalize characters         │
│      │      └─▶ English: Basic cleaning              │
│      │                                                 │
│      ├─▶ TextChunker                                 │
│      │      │                                          │
│      │      ├─▶ Split by sentences                    │
│      │      ├─▶ Create overlapping chunks            │
│      │      ├─▶ Size: 512 chars (configurable)       │
│      │      └─▶ Overlap: 50 chars                    │
│      │                                                 │
│      ▼                                                 │
│   TextChunks[]                                        │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 3. EMBEDDING GENERATION                               │
│                                                        │
│   For each chunk:                                     │
│      │                                                 │
│      ├─▶ EmbeddingGenerator                          │
│      │      │                                          │
│      │      ├─▶ Model: multilingual-e5-large         │
│      │      ├─▶ Dimension: 1024                       │
│      │      ├─▶ Prefix: "passage: " + text           │
│      │      └─▶ Normalize to unit length             │
│      │                                                 │
│      ▼                                                 │
│   Embeddings[1024]                                    │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 4. VECTOR INDEXING                                    │
│                                                        │
│   VectorStore (ChromaDB or FAISS)                    │
│      │                                                 │
│      ├─▶ Store: chunk_text                           │
│      ├─▶ Store: embedding_vector[1024]               │
│      ├─▶ Store: metadata                             │
│      └─▶ Index for fast retrieval                    │
│                                                        │
│   Ready for queries!                                  │
└──────────────────────────────────────────────────────┘

───────────────────────────────────────────────────────────

USER ASKS QUESTION
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 5. QUERY PROCESSING                                   │
│                                                        │
│   Question: "What is machine learning?"              │
│      │                                                 │
│      ├─▶ Detect language (EN/AR)                     │
│      │                                                 │
│      ├─▶ Generate query embedding                    │
│      │      │                                          │
│      │      └─▶ Prefix: "query: " + question         │
│      │                                                 │
│      ▼                                                 │
│   Query Embedding[1024]                               │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 6. SEMANTIC RETRIEVAL                                 │
│                                                        │
│   Retriever (Semantic or Hybrid)                     │
│      │                                                 │
│      ├─▶ Vector similarity search                    │
│      │      ├─▶ Cosine similarity                    │
│      │      └─▶ Top-K results (default: 5)           │
│      │                                                 │
│      ├─▶ Optional: Keyword matching (Hybrid)         │
│      │                                                 │
│      ├─▶ Filter by similarity threshold (0.7)        │
│      │                                                 │
│      ├─▶ Rerank results                              │
│      │                                                 │
│      ▼                                                 │
│   Retrieved Chunks + Scores                           │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 7. ANSWER GENERATION                                  │
│                                                        │
│   AnswerGenerator (Gemini API)                       │
│      │                                                 │
│      ├─▶ Build context from chunks                   │
│      │      └─▶ [Source 1] chunk1                    │
│      │          [Source 2] chunk2                     │
│      │          ...                                    │
│      │                                                 │
│      ├─▶ Build prompt                                │
│      │      ├─▶ System: "Answer using context..."    │
│      │      ├─▶ Context: [Sources]                   │
│      │      └─▶ Question: "..."                      │
│      │                                                 │
│      ├─▶ Generate with Gemini                        │
│      │      ├─▶ Temperature: 0.3                     │
│      │      └─▶ Max tokens: 1024                     │
│      │                                                 │
│      ▼                                                 │
│   Generated Answer                                    │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 8. RESPONSE FORMATTING                                │
│                                                        │
│   CitationFormatter                                   │
│      │                                                 │
│      ├─▶ Format: text / json / markdown              │
│      │                                                 │
│      ├─▶ Add answer                                  │
│      │                                                 │
│      ├─▶ Add sources with citations                  │
│      │      ├─▶ [1] file.pdf (Page 3) - 0.92        │
│      │      └─▶ [2] doc.txt - 0.87                   │
│      │                                                 │
│      ▼                                                 │
│   Formatted Response                                  │
└──────────────────────────────────────────────────────┘
    │
    ▼
RETURN TO USER
```

## Component Architecture

```
┌─────────────────────────────────────────────────────┐
│                  MultilingualRAG                     │
│                (Main Orchestrator)                   │
└───────────────────┬─────────────────────────────────┘
                    │
        ┌───────────┼───────────┬─────────────┐
        │           │           │             │
        ▼           ▼           ▼             ▼
┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
│Document  │ │  Text    │ │Embedding │ │Vector    │
│Loader    │ │Processor │ │Generator │ │Store     │
└──────────┘ └──────────┘ └──────────┘ └──────────┘
     │            │            │             │
     │            │            │             │
     ▼            ▼            ▼             ▼
┌─────────────────────────────────────────────────────┐
│              Processing Pipeline                     │
│                                                       │
│  Load → Normalize → Chunk → Embed → Index          │
└─────────────────────────────────────────────────────┘

        ┌───────────┼───────────┐
        │           │           │
        ▼           ▼           ▼
┌──────────┐ ┌──────────┐ ┌──────────┐
│Semantic  │ │  Answer  │ │Citation  │
│Retriever │ │Generator │ │Formatter │
└──────────┘ └──────────┘ └──────────┘
     │            │            │
     │            │            │
     ▼            ▼            ▼
┌─────────────────────────────────────────────────────┐
│              Query Pipeline                          │
│                                                       │
│  Retrieve → Generate → Format → Return              │
└─────────────────────────────────────────────────────┘
```

## Module Dependencies

```
config/
    └─▶ settings.py (Configuration management)

src/ingestion/
    ├─▶ document_loader.py
    │      └─▶ Uses: unstructured, pandas, pypdf
    └─▶ __init__.py

src/preprocessing/
    ├─▶ text_processor.py
    │      ├─▶ TextNormalizer
    │      ├─▶ ArabicNormalizer (RTL handling)
    │      ├─▶ TextChunker
    │      └─▶ TableProcessor
    └─▶ Uses: arabic-reshaper, python-bidi

src/embeddings/
    ├─▶ embedding_generator.py
    │      ├─▶ EmbeddingGenerator
    │      └─▶ MultilingualEmbedder
    └─▶ Uses: sentence-transformers

src/retrieval/
    ├─▶ vector_store.py
    │      ├─▶ ChromaDBStore
    │      └─▶ FAISSStore
    ├─▶ retriever.py
    │      ├─▶ SemanticRetriever
    │      ├─▶ HybridRetriever
    │      └─▶ MultiQueryRetriever
    └─▶ Uses: chromadb, faiss

src/generation/
    ├─▶ answer_generator.py
    │      ├─▶ AnswerGenerator
    │      └─▶ CitationFormatter
    └─▶ Uses: google-generativeai

src/utils/
    └─▶ helpers.py (Utility functions)

src/rag_system.py
    ├─▶ MultilingualRAG (Main class)
    └─▶ RAGPipeline (Simplified interface)
```

## Data Models

```
Document
├─▶ content: str
├─▶ metadata: dict
├─▶ doc_id: str
├─▶ source: str
├─▶ page_number: int?
├─▶ element_type: str?
└─▶ language: str?

TextChunk
├─▶ text: str
├─▶ chunk_id: str
├─▶ doc_id: str
├─▶ metadata: dict
├─▶ start_char: int
└─▶ end_char: int

GeneratedAnswer
├─▶ answer: str
├─▶ sources: list[dict]
├─▶ query: str
├─▶ language: str
└─▶ metadata: dict?
```

## Technology Stack

```
┌─────────────────────────────────────┐
│         Application Layer            │
│  Python 3.10+, FastAPI (optional)   │
└─────────────────────────────────────┘
              │
┌─────────────────────────────────────┐
│         Business Logic               │
│    RAG System, Orchestration        │
└─────────────────────────────────────┘
              │
┌─────────────┬───────────┬───────────┐
│   Ingest    │  Process  │  Generate │
│             │           │           │
│ Unstructured│  Arabic   │  Gemini   │
│   Pandas    │  Reshape  │    API    │
│   PyPDF     │   BIDI    │           │
└─────────────┴───────────┴───────────┘
              │
┌─────────────┬───────────────────────┐
│  Embeddings │    Vector Store       │
│             │                       │
│   mmE5      │  ChromaDB / FAISS    │
│ Transformers│                       │
└─────────────┴───────────────────────┘
```

## Scalability Architecture

```
Single Machine (Current)
┌────────────────────────────┐
│      RAG Application       │
│  ┌──────────────────────┐  │
│  │   Python Process     │  │
│  │  ┌───────────────┐   │  │
│  │  │ Embeddings    │   │  │
│  │  └───────────────┘   │  │
│  │  ┌───────────────┐   │  │
│  │  │ Vector Store  │   │  │
│  │  └───────────────┘   │  │
│  └──────────────────────┘  │
└────────────────────────────┘

Future: Distributed (Phase 2+)
┌────────────┐  ┌────────────┐
│  API       │  │  Workers   │
│  Gateway   │─▶│  (Process) │
└────────────┘  └────────────┘
      │               │
      ▼               ▼
┌────────────────────────────┐
│    Milvus Cluster          │
│  (Distributed Vector DB)   │
└────────────────────────────┘
```

## Security Architecture

```
┌───────────────────────────────┐
│       Application             │
│                               │
│  ┌─────────────────────┐     │
│  │  Environment Vars   │     │
│  │  (.env file)        │     │
│  │  - API Keys         │     │
│  │  - Secrets          │     │
│  └─────────────────────┘     │
│           │                   │
│           ▼                   │
│  ┌─────────────────────┐     │
│  │  Config Module      │     │
│  │  (Secure Loading)   │     │
│  └─────────────────────┘     │
│           │                   │
│           ▼                   │
│  ┌─────────────────────┐     │
│  │  Application Code   │     │
│  │  (No Hardcoded Keys)│     │
│  └─────────────────────┘     │
└───────────────────────────────┘

External Services:
- Gemini API (HTTPS)
- Protected by API keys
- No data persistence on cloud
```

## Performance Characteristics

```
Indexing Performance:
┌────────────────┬──────────┐
│ Documents      │ Time     │
├────────────────┼──────────┤
│ 10 docs        │ 30s      │
│ 100 docs       │ 3min     │
│ 1000 docs      │ 30min    │
└────────────────┴──────────┘

Query Performance:
┌────────────────┬──────────┐
│ Operation      │ Time     │
├────────────────┼──────────┤
│ Embedding      │ 50ms     │
│ Vector Search  │ 100ms    │
│ LLM Generation │ 1-2s     │
│ Total          │ 1-3s     │
└────────────────┴──────────┘
```

---

This architecture is designed for:
- ✅ Modularity: Easy to extend
- ✅ Scalability: Can grow to distributed
- ✅ Maintainability: Clear separation of concerns
- ✅ Testability: Each component testable independently
- ✅ Multilingual: English + Arabic support built-in
