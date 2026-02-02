# API Reference

## Overview

This document provides detailed API documentation for the Multilingual RAG system.

## Core Classes

### MultilingualRAG

Main class for the RAG system.

```python
from src.rag_system import MultilingualRAG

rag = MultilingualRAG(
    vector_store_type="chromadb",  # or "faiss"
    embedding_model="intfloat/multilingual-e5-large",
    use_hybrid_search=True,
    api_key="your_gemini_key"
)
```

#### Methods

##### `ingest_document(file_path: str) -> int`

Ingest a single document.

**Parameters:**
- `file_path` (str): Path to the document file

**Returns:**
- int: Number of chunks created

**Example:**
```python
num_chunks = rag.ingest_document("data/document.pdf")
print(f"Created {num_chunks} chunks")
```

##### `ingest_directory(directory_path: str, recursive: bool = True) -> int`

Ingest all documents from a directory.

**Parameters:**
- `directory_path` (str): Path to directory
- `recursive` (bool): Search subdirectories

**Returns:**
- int: Total chunks created

**Example:**
```python
num_chunks = rag.ingest_directory("data/documents", recursive=True)
```

##### `query(question: str, language: str = None, top_k: int = None, return_format: str = "text") -> Dict[str, Any]`

Query the RAG system.

**Parameters:**
- `question` (str): User's question
- `language` (str, optional): Response language ('en', 'ar', or None for auto-detect)
- `top_k` (int, optional): Number of chunks to retrieve
- `return_format` (str): Output format ('text', 'json', 'markdown')

**Returns:**
- Dict with keys:
  - `answer` (str): Generated answer
  - `sources` (List[Dict]): Source citations
  - `formatted_response` (str): Formatted output
  - `query` (str): Original question
  - `language` (str): Detected/specified language
  - `num_sources` (int): Number of sources

**Example:**
```python
result = rag.query(
    "What is machine learning?",
    language="en",
    top_k=5,
    return_format="markdown"
)
print(result["answer"])
```

##### `batch_query(questions: List[str], language: str = None) -> List[Dict[str, Any]]`

Process multiple queries.

**Parameters:**
- `questions` (List[str]): List of questions
- `language` (str, optional): Response language

**Returns:**
- List of query results

**Example:**
```python
questions = ["What is AI?", "ما هو التعلم الآلي؟"]
results = rag.batch_query(questions)
```

##### `get_stats() -> Dict[str, Any]`

Get system statistics.

**Returns:**
- Dict with statistics about indexed documents and vector store

**Example:**
```python
stats = rag.get_stats()
print(f"Total chunks: {stats['vector_store']['total_chunks']}")
```

##### `delete_document(doc_id: str)`

Delete a document from the system.

**Parameters:**
- `doc_id` (str): Document identifier

**Example:**
```python
rag.delete_document("document_123")
```

---

### RAGPipeline

Simplified interface for common use cases.

```python
from src.rag_system import RAGPipeline

pipeline = RAGPipeline(data_directory="data/documents")
```

#### Methods

##### `ask(question: str, language: str = None) -> str`

Simple question-answering interface.

**Parameters:**
- `question` (str): User's question
- `language` (str, optional): Response language

**Returns:**
- str: Formatted answer with citations

**Example:**
```python
answer = pipeline.ask("What is AI?")
print(answer)
```

##### `add_documents(path: str)`

Add documents to the system.

**Parameters:**
- `path` (str): Path to file or directory

**Example:**
```python
pipeline.add_documents("data/new_documents/")
```

---

## Document Processing

### DocumentLoader

Loads and parses documents.

```python
from src.ingestion import DocumentLoader

loader = DocumentLoader()
```

#### Methods

##### `load_file(file_path: str) -> List[Document]`

Load a single file.

**Supported formats:**
- PDF (.pdf)
- Word (.docx)
- Text (.txt)
- CSV (.csv)
- Excel (.xlsx, .xls)

**Parameters:**
- `file_path` (str): Path to file

**Returns:**
- List of Document objects

**Example:**
```python
documents = loader.load_file("report.pdf")
for doc in documents:
    print(f"Content: {doc.content[:100]}...")
    print(f"Language: {doc.language}")
```

##### `load_directory(directory_path: str, recursive: bool = True) -> List[Document]`

Load all documents from directory.

**Parameters:**
- `directory_path` (str): Directory path
- `recursive` (bool): Search subdirectories

**Returns:**
- List of Document objects

---

### TextNormalizer

Normalizes multilingual text.

```python
from src.preprocessing import TextNormalizer

normalizer = TextNormalizer()
```

#### Methods

##### `normalize(text: str, language: str = None) -> str`

Normalize text.

**Parameters:**
- `text` (str): Input text
- `language` (str, optional): Language code ('en', 'ar', or None)

**Returns:**
- str: Normalized text

**Example:**
```python
text = "  مَرْحَبًا   بِكَ  "
normalized = normalizer.normalize(text, language="ar")
print(normalized)  # "مرحبا بك"
```

---

### TextChunker

Splits text into chunks.

```python
from src.preprocessing import TextChunker

chunker = TextChunker(
    chunk_size=512,
    chunk_overlap=50,
    respect_sentence_boundaries=True
)
```

#### Methods

##### `chunk_text(text: str, doc_id: str, metadata: Dict = None) -> List[TextChunk]`

Split text into chunks.

**Parameters:**
- `text` (str): Input text
- `doc_id` (str): Document identifier
- `metadata` (Dict, optional): Additional metadata

**Returns:**
- List of TextChunk objects

**Example:**
```python
chunks = chunker.chunk_text(
    text="Long document text...",
    doc_id="doc_1",
    metadata={"source": "file.txt"}
)
```

---

## Embeddings

### EmbeddingGenerator

Generates multilingual embeddings.

```python
from src.embeddings import EmbeddingGenerator

generator = EmbeddingGenerator(
    model_name="intfloat/multilingual-e5-large",
    device="cpu",  # or "cuda", "mps"
    batch_size=32
)
```

#### Methods

##### `encode_queries(queries: Union[str, List[str]]) -> np.ndarray`

Encode queries for retrieval.

**Parameters:**
- `queries` (str or List[str]): Query text(s)

**Returns:**
- numpy array of embeddings

**Example:**
```python
query_embedding = generator.encode_queries("What is AI?")
```

##### `encode_documents(documents: Union[str, List[str]]) -> np.ndarray`

Encode documents for indexing.

**Parameters:**
- `documents` (str or List[str]): Document text(s)

**Returns:**
- numpy array of embeddings

**Example:**
```python
doc_embeddings = generator.encode_documents([
    "Document 1 content",
    "Document 2 content"
])
```

---

## Retrieval

### SemanticRetriever

Retrieves relevant chunks.

```python
from src.retrieval import SemanticRetriever

retriever = SemanticRetriever(
    vector_store=vector_store,
    embedding_generator=embedding_generator,
    top_k=5,
    similarity_threshold=0.7
)
```

#### Methods

##### `retrieve(query: str, top_k: int = None, filters: Dict = None, language: str = None) -> List[Tuple[TextChunk, float]]`

Retrieve relevant chunks.

**Parameters:**
- `query` (str): Search query
- `top_k` (int, optional): Number of results
- `filters` (Dict, optional): Metadata filters
- `language` (str, optional): Query language

**Returns:**
- List of (chunk, score) tuples

**Example:**
```python
results = retriever.retrieve(
    query="machine learning applications",
    top_k=5,
    filters={"doc_type": "research"}
)

for chunk, score in results:
    print(f"Score: {score:.2f}")
    print(f"Text: {chunk.text[:100]}...")
```

---

### HybridRetriever

Combines semantic and keyword search.

```python
from src.retrieval import HybridRetriever

retriever = HybridRetriever(
    vector_store=vector_store,
    embedding_generator=embedding_generator,
    alpha=0.7  # Weight for semantic vs keyword
)
```

Same interface as `SemanticRetriever` but with improved accuracy.

---

## Generation

### AnswerGenerator

Generates answers with citations.

```python
from src.generation import AnswerGenerator

generator = AnswerGenerator(
    api_key="your_gemini_key",
    model_name="gemini-1.5-flash",
    max_output_tokens=1024,
    temperature=0.3
)
```

#### Methods

##### `generate_answer(query: str, retrieved_chunks: List[Tuple[TextChunk, float]], language: str = "en") -> GeneratedAnswer`

Generate grounded answer.

**Parameters:**
- `query` (str): User's question
- `retrieved_chunks` (List): Retrieved context
- `language` (str): Response language

**Returns:**
- GeneratedAnswer object with:
  - `answer` (str): Generated answer
  - `sources` (List[Dict]): Citations
  - `query` (str): Original question
  - `language` (str): Response language
  - `metadata` (Dict): Additional info

**Example:**
```python
answer = generator.generate_answer(
    query="What is AI?",
    retrieved_chunks=retrieved_results,
    language="en"
)

print(answer.answer)
for source in answer.sources:
    print(f"[{source['id']}] {source['source_file']}")
```

---

## Configuration

### Settings

All settings are configured via environment variables in `.env`:

```python
from config import settings

# Access settings
print(settings.embedding_model)
print(settings.chunk_size)
print(settings.top_k_results)
```

**Available Settings:**

| Setting | Default | Description |
|---------|---------|-------------|
| `GEMINI_API_KEY` | Required | Google Gemini API key |
| `VECTOR_STORE_TYPE` | chromadb | Vector store type |
| `EMBEDDING_MODEL` | multilingual-e5-large | Embedding model |
| `EMBEDDING_DEVICE` | cpu | Device (cpu/cuda/mps) |
| `CHUNK_SIZE` | 512 | Chunk size in characters |
| `CHUNK_OVERLAP` | 50 | Overlap between chunks |
| `TOP_K_RESULTS` | 5 | Number of results |
| `SIMILARITY_THRESHOLD` | 0.7 | Minimum similarity |
| `MAX_OUTPUT_TOKENS` | 1024 | Max generation tokens |
| `TEMPERATURE` | 0.3 | Generation temperature |

---

## Data Models

### Document

```python
@dataclass
class Document:
    content: str
    metadata: Dict[str, Any]
    doc_id: str
    source: str
    page_number: Optional[int] = None
    element_type: Optional[str] = None
    language: Optional[str] = None
```

### TextChunk

```python
@dataclass
class TextChunk:
    text: str
    chunk_id: str
    doc_id: str
    metadata: Dict[str, Any]
    start_char: int
    end_char: int
```

### GeneratedAnswer

```python
@dataclass
class GeneratedAnswer:
    answer: str
    sources: List[Dict[str, Any]]
    query: str
    language: str
    metadata: Dict[str, Any] = None
```

---

## Utilities

### Logging

```python
from src.utils import setup_logging

setup_logging(
    log_level="INFO",
    log_file="logs/rag.log"
)
```

### Helper Functions

```python
from src.utils import (
    count_tokens_approximate,
    truncate_text,
    format_file_size
)

# Estimate tokens
tokens = count_tokens_approximate("Some text")

# Truncate long text
short = truncate_text("Long text...", max_length=100)

# Format file size
size = format_file_size(1048576)  # "1.0 MB"
```

---

## Command Line Interface

```bash
# Ingest documents
python cli.py ingest data/documents/ --recursive

# Query
python cli.py query "What is AI?" --language en

# Interactive mode
python cli.py interactive

# Show statistics
python cli.py stats

# Clear vector store
python cli.py clear --force
```

---

## Error Handling

All methods raise appropriate exceptions:

```python
try:
    rag.ingest_document("nonexistent.pdf")
except FileNotFoundError as e:
    print(f"File not found: {e}")

try:
    result = rag.query("Question?")
except Exception as e:
    print(f"Query error: {e}")
```

---

## Best Practices

1. **Initialization**: Create one `MultilingualRAG` instance and reuse it
2. **Batch Processing**: Use `batch_query` for multiple questions
3. **Error Handling**: Always wrap API calls in try-except
4. **Memory**: Close/cleanup when done with large operations
5. **API Keys**: Never hardcode, always use environment variables

---

## Examples

See [examples.py](examples.py) for complete examples including:
- Basic usage
- Multilingual queries
- Table processing
- Mixed-language content
- Batch processing

---

## Version

Current version: 0.1.0 (Phase 1)

For updates and issues, see the GitHub repository or contact the development team.
