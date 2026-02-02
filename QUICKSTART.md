# 🚀 Quick Start Guide

## 5-Minute Setup

### 1. Install Dependencies (2 min)

```bash
cd /Users/admin/Documents/Percevio/RAG
pip install -r requirements.txt
```

### 2. Configure API Key (1 min)

```bash
# Copy example config
cp .env.example .env

# Edit and add your Gemini API key
# Get one at: https://makersuite.google.com/app/apikey
nano .env
```

Add this line to `.env`:
```
GEMINI_API_KEY=your_actual_key_here
```

### 3. Run Quick Start (2 min)

```bash
python quickstart.py
```

You should see sample documents being created, indexed, and queried in both English and Arabic!

---

## Your First Query

### Option 1: Python Code

```python
from src.rag_system import RAGPipeline

# Initialize with your documents
pipeline = RAGPipeline(data_directory="data/sample_documents")

# Ask a question
answer = pipeline.ask("What is artificial intelligence?")
print(answer)
```

### Option 2: Command Line

```bash
# Interactive mode
python cli.py interactive

# Single query
python cli.py query "What is machine learning?"

# Arabic query
python cli.py query "ما هو الذكاء الاصطناعي؟" --language ar
```

### Option 3: Jupyter Notebook

```bash
jupyter notebook tutorial.ipynb
```

---

## Adding Your Documents

### Supported Formats
- PDF (`.pdf`)
- Word (`.docx`)
- Text (`.txt`)
- CSV (`.csv`)
- Excel (`.xlsx`, `.xls`)

### Add Documents

```python
from src.rag_system import MultilingualRAG

rag = MultilingualRAG()

# Single file
rag.ingest_document("path/to/document.pdf")

# Entire directory
rag.ingest_directory("path/to/documents/")
```

Or via CLI:
```bash
python cli.py ingest path/to/documents/ --recursive
```

---

## Common Tasks

### Task 1: Process PDF Documents

```python
rag = MultilingualRAG()
rag.ingest_document("report.pdf")
result = rag.query("Summarize the key findings")
print(result["answer"])
```

### Task 2: Search Tables

```python
# Works with CSV and Excel files automatically
rag.ingest_document("data.csv")
result = rag.query("What products cost less than $100?")
```

### Task 3: Bilingual Queries

```python
# Ask in Arabic
result = rag.query("ما هي الفوائد الرئيسية؟", language="ar")
print(result["answer"])  # Response in Arabic

# Ask in English
result = rag.query("What are the main benefits?", language="en")
print(result["answer"])  # Response in English
```

### Task 4: Get Citations

```python
result = rag.query("What is AI?")

print("Answer:", result["answer"])
print("\nSources:")
for source in result["sources"]:
    print(f"  [{source['id']}] {source['source_file']} (score: {source['score']:.2f})")
```

---

## Troubleshooting

### Problem: "GEMINI_API_KEY not found"

**Solution:**
```bash
# Make sure .env exists
ls .env

# Check contents
cat .env

# Should contain: GEMINI_API_KEY=your_key_here
```

### Problem: "No module named 'src'"

**Solution:**
```python
# Add this at the top of your script
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
```

### Problem: Out of memory

**Solution:** Use a smaller embedding model in `.env`:
```
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

### Problem: Arabic text looks broken

**Solution:** This is a terminal display issue. The text is stored correctly. Use a modern terminal like iTerm2 (Mac) or Windows Terminal.

---

## Next Steps

### Learn More
1. **Read the docs**: [README.md](README.md) - Full documentation
2. **Try examples**: `python examples.py` - 4 different examples
3. **API reference**: [API_REFERENCE.md](API_REFERENCE.md) - Complete API docs
4. **Interactive tutorial**: `jupyter notebook tutorial.ipynb`

### Customize
Edit `.env` to customize:
- Chunk size: `CHUNK_SIZE=512`
- Number of results: `TOP_K_RESULTS=5`
- Similarity threshold: `SIMILARITY_THRESHOLD=0.7`
- Temperature: `TEMPERATURE=0.3`

### Advanced Usage
```python
# Use hybrid search for better accuracy
rag = MultilingualRAG(use_hybrid_search=True)

# Use FAISS for faster search
rag = MultilingualRAG(vector_store_type="faiss")

# Batch processing
questions = ["Q1", "Q2", "Q3"]
results = rag.batch_query(questions)

# Filter by metadata
result = rag.retriever.retrieve(
    query="machine learning",
    filters={"doc_type": "research"}
)
```

---

## Project Structure

```
RAG/
├── src/               # Main source code
├── data/              # Your documents go here
├── config/            # Configuration
├── tests/             # Unit tests
├── examples.py        # Usage examples
├── quickstart.py      # Quick start script
├── cli.py             # Command-line interface
├── tutorial.ipynb     # Jupyter tutorial
└── README.md          # Full documentation
```

---

## Getting Help

1. **Check examples**: [examples.py](examples.py)
2. **Read setup guide**: [SETUP.md](SETUP.md)
3. **API reference**: [API_REFERENCE.md](API_REFERENCE.md)
4. **Phase 1 report**: [PHASE1_REPORT.md](PHASE1_REPORT.md)

---

## Useful Commands

```bash
# Quick start
python quickstart.py

# Run examples
python examples.py

# Interactive mode
python cli.py interactive

# Ingest documents
python cli.py ingest data/documents/

# Query from command line
python cli.py query "Your question here?"

# Show statistics
python cli.py stats

# Run tests
pytest tests/ -v

# Clear and restart
python cli.py clear --force
python quickstart.py
```

---

## What's Next?

You now have a working multilingual RAG system! 🎉

**Try it out:**
1. Add your own documents to `data/sample_documents/`
2. Run queries in English and Arabic
3. Explore different output formats
4. Customize the settings

**Future Phases:**
- Phase 2: Image and visual content processing
- Phase 3: Advanced OCR for scanned documents
- Phase 4: Multimodal generation

---

## Quick Reference Card

| Task | Command |
|------|---------|
| Install | `pip install -r requirements.txt` |
| Configure | Edit `.env` file |
| Quick test | `python quickstart.py` |
| Add docs | `python cli.py ingest path/` |
| Query | `python cli.py query "Question?"` |
| Interactive | `python cli.py interactive` |
| Statistics | `python cli.py stats` |
| Examples | `python examples.py` |
| Notebook | `jupyter notebook tutorial.ipynb` |
| Tests | `pytest tests/ -v` |

---

**Ready to start?** Run `python quickstart.py` now! 🚀
