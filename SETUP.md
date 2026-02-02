# Setup Guide - Multilingual RAG System

## Prerequisites

- **Python**: 3.10 or higher
- **RAM**: 8GB minimum (16GB recommended for larger models)
- **Storage**: 5GB for models and dependencies
- **API Key**: Google Gemini API key

## Step-by-Step Setup

### 1. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate on macOS/Linux
source venv/bin/activate

# Activate on Windows
# venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: This may take 5-10 minutes as it downloads embedding models and libraries.

### 3. Configure Environment Variables

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your Gemini API key
# nano .env  # or use any text editor
```

Your `.env` file should contain:
```
GEMINI_API_KEY=your_actual_api_key_here
```

**Getting a Gemini API Key:**
1. Go to https://makersuite.google.com/app/apikey
2. Sign in with your Google account
3. Click "Create API Key"
4. Copy the key to your `.env` file

### 5. Verify Installation

```bash
# Run quick start
python quickstart.py
```

If successful, you should see:
- Documents being ingested
- Sample queries being answered
- Citations and sources displayed

## Directory Structure

After setup, your project should look like:

```
RAG/
├── config/                 # Configuration files
│   ├── __init__.py
│   └── settings.py
├── src/                    # Source code
│   ├── ingestion/         # Document loading
│   ├── preprocessing/     # Text processing
│   ├── embeddings/        # Embedding generation
│   ├── retrieval/         # Search and retrieval
│   ├── generation/        # Answer generation
│   ├── utils/             # Utilities
│   └── rag_system.py      # Main system
├── tests/                 # Unit tests
├── data/                  # Data directory (created on first run)
│   ├── sample_documents/  # Your documents go here
│   └── vector_store/      # Vector database
├── logs/                  # Log files (created on first run)
├── examples.py            # Usage examples
├── quickstart.py          # Quick start script
├── requirements.txt       # Dependencies
├── .env                   # Your configuration (create this)
└── README.md             # Documentation
```

## Troubleshooting

### Issue: Import Errors

```bash
# Make sure you're in the virtual environment
source venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt
```

### Issue: API Key Not Found

```bash
# Check if .env file exists
ls -la .env

# Verify content
cat .env

# Make sure it contains:
# GEMINI_API_KEY=your_key_here
```

### Issue: Out of Memory

If you run out of memory:

1. Use a smaller embedding model in `.env`:
   ```
   EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
   ```

2. Reduce chunk size:
   ```
   CHUNK_SIZE=256
   ```

### Issue: ChromaDB Errors

```bash
# Clear vector store
rm -rf data/vector_store/

# Restart the system
python quickstart.py
```

### Issue: Arabic Text Display Issues

If Arabic text appears broken or reversed in your terminal:
- This is a terminal display issue, not a system issue
- The text is stored correctly
- Use a modern terminal with RTL support (e.g., iTerm2, Windows Terminal)

## Testing

Run the test suite:

```bash
# Install test dependencies
pip install pytest pytest-asyncio

# Run tests
pytest tests/ -v
```

## Performance Optimization

### For Faster Inference

1. **Use GPU** (if available):
   ```
   # In .env
   EMBEDDING_DEVICE=cuda  # For NVIDIA GPUs
   # or
   EMBEDDING_DEVICE=mps   # For Apple Silicon
   ```

2. **Use FAISS** instead of ChromaDB:
   ```
   # In .env
   VECTOR_STORE_TYPE=faiss
   ```

### For Lower Memory Usage

1. **Reduce batch size**: Modify `batch_size` in embedding generation
2. **Use smaller model**: Change `EMBEDDING_MODEL` to a smaller variant
3. **Process documents in batches**: Instead of ingesting all at once

## Next Steps

1. **Add Your Documents**: Place your files in `data/sample_documents/`
2. **Run Examples**: `python examples.py`
3. **Customize Settings**: Edit `.env` for your use case
4. **Integrate**: Import and use in your applications

## Getting Help

- Check [README.md](README.md) for usage documentation
- Review [examples.py](examples.py) for code samples
- Open an issue for bugs or feature requests

## Common Workflows

### Adding New Documents

```bash
# Place documents in data directory
cp /path/to/your/docs/* data/sample_documents/

# Run the ingestion
python -c "
from src.rag_system import RAGPipeline
pipeline = RAGPipeline(data_directory='data/sample_documents')
print('Documents indexed successfully!')
"
```

### Querying from Command Line

```bash
python -c "
from src.rag_system import RAGPipeline
pipeline = RAGPipeline(data_directory='data/sample_documents')
answer = pipeline.ask('Your question here?')
print(answer)
"
```

### Clearing and Reindexing

```bash
# Remove vector store
rm -rf data/vector_store/

# Rerun ingestion
python quickstart.py
```

## Production Deployment

For production deployment:

1. **Use environment variables** for all configuration
2. **Set up proper logging**: Configure log rotation
3. **Use persistent storage**: Mount vector store to persistent volume
4. **Monitor performance**: Track query latency and accuracy
5. **Implement caching**: Cache frequent queries
6. **Set up backup**: Regular backups of vector store

See the main README.md for more details.
