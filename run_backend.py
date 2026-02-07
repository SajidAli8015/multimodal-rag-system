#!/usr/bin/env python3
"""Run the FastAPI backend server."""

import os

# Force HuggingFace/Transformers cache to project-local folders (Windows-safe)
os.environ["HF_HOME"] = os.path.abspath(".hf_home")
os.environ["HF_HUB_CACHE"] = os.path.abspath(".hf_cache")
os.environ["TRANSFORMERS_CACHE"] = os.path.abspath(".hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


import uvicorn
from src.api.main import app

if __name__ == "__main__":
    print("🚀 Starting FastAPI Backend Server...")
    print("📖 API Documentation: http://localhost:8000/docs")
    print("🔍 Health Check: http://localhost:8000/health")
    print("\n Press Ctrl+C to stop\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )
