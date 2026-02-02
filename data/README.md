# Data Directory

This directory stores your documents and the vector database.

## Structure

```
data/
├── sample_documents/     # Place your documents here
│   ├── *.pdf            # PDF files
│   ├── *.docx           # Word documents
│   ├── *.txt            # Text files
│   ├── *.csv            # CSV tables
│   └── *.xlsx           # Excel files
│
└── vector_store/         # Vector database (auto-created)
    └── chromadb/        # ChromaDB files
```

## Adding Documents

### Supported Formats
- **PDF** (`.pdf`) - Reports, papers, books
- **Word** (`.docx`) - Documents, articles
- **Text** (`.txt`) - Plain text files
- **CSV** (`.csv`) - Data tables
- **Excel** (`.xlsx`, `.xls`) - Spreadsheets

### How to Add
1. Copy your files to `sample_documents/`
2. Run the ingestion:
   ```bash
   python cli.py ingest data/sample_documents/
   ```
3. Or use Python:
   ```python
   from src.rag_system import RAGPipeline
   pipeline = RAGPipeline(data_directory="data/sample_documents")
   ```

## Language Support
- **English**: Fully supported
- **Arabic**: Fully supported with RTL handling
- **Mixed**: Documents with both languages work seamlessly

## File Organization

### Recommended Structure
```
sample_documents/
├── english/
│   ├── reports/
│   └── articles/
├── arabic/
│   ├── تقارير/
│   └── مقالات/
└── mixed/
    └── bilingual_docs/
```

### Tips
- Keep related documents in subdirectories
- Use descriptive file names
- Include metadata in file names if helpful
- Organize by topic, date, or language

## Vector Store

### What is it?
The vector store contains:
- Embeddings (numerical representations) of your documents
- Metadata about each chunk
- Indexes for fast similarity search

### Management

**View stats:**
```bash
python cli.py stats
```

**Clear and rebuild:**
```bash
python cli.py clear
python cli.py ingest data/sample_documents/
```

**Backup:**
```bash
cp -r data/vector_store data/vector_store_backup
```

## Examples

### Example 1: Technical Documentation
```
sample_documents/
└── tech_docs/
    ├── api_reference.pdf
    ├── user_guide.docx
    └── faq.txt
```

### Example 2: Research Papers
```
sample_documents/
└── research/
    ├── paper1.pdf
    ├── paper2.pdf
    └── citations.csv
```

### Example 3: Multilingual Content
```
sample_documents/
├── english/
│   └── business_plan.docx
├── arabic/
│   └── خطة_العمل.docx
└── bilingual/
    └── summary.pdf
```

## Size Considerations

### Disk Space
- **Documents**: Depends on your files
- **Vector Store**: ~10MB per 1000 document chunks
- **Logs**: Usually < 1MB

### Performance
- **< 100 documents**: Instant search
- **100-1000 documents**: Very fast
- **1000+ documents**: Still fast, consider FAISS

## Troubleshooting

### Issue: Documents not being found
**Check:**
- Files are in `sample_documents/` directory
- File extensions are supported
- Files are not corrupted

### Issue: Vector store errors
**Solution:**
```bash
python cli.py clear --force
python cli.py ingest data/sample_documents/
```

### Issue: Out of disk space
**Clean up:**
```bash
# Remove old vector store
rm -rf data/vector_store/

# Remove sample documents if needed
rm -rf data/sample_documents/
```

## Best Practices

1. **Organize** documents in meaningful folders
2. **Backup** important vector stores before clearing
3. **Monitor** disk space usage
4. **Clean** unused documents regularly
5. **Test** with small datasets first

## Security Note

⚠️ **Important**: 
- This directory may contain sensitive documents
- Vector store contains embeddings of your data
- Both are excluded from git (see `.gitignore`)
- Backup securely if needed

## Quick Commands

```bash
# Add documents
cp /path/to/docs/* data/sample_documents/

# Ingest
python cli.py ingest data/sample_documents/

# Query
python cli.py query "Your question?"

# Stats
python cli.py stats

# Clear
python cli.py clear
```

---

For more information, see the main [README.md](../README.md)
