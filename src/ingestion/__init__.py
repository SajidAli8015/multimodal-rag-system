"""Document ingestion package."""
# Use Docling-based loader as default for better document parsing
from .document_loader_docling import DocumentLoader, Document
# Legacy loader still available as document_loader.py

__all__ = ["DocumentLoader", "Document"]
