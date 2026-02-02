"""
Quick start script for testing the RAG system.
Creates sample documents and runs a simple query.
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Ensure we can import from src
sys.path.insert(0, str(Path(__file__).parent))

from src.rag_system import RAGPipeline


def main():
    """Quick start demonstration."""
    print("🚀 Multilingual RAG System - Quick Start\n")
    
    # Check for API key
    if not os.getenv("GEMINI_API_KEY"):
        print("⚠️  Warning: GEMINI_API_KEY not found in environment")
        print("Please set your API key:")
        print("  export GEMINI_API_KEY='your-api-key-here'")
        print("\nOr create a .env file with:")
        print("  GEMINI_API_KEY=your-api-key-here")
        return
    
    # Create sample data
    print("📝 Creating sample documents...")
    data_dir = Path("data/sample_documents")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample English document
    (data_dir / "ai_basics.txt").write_text("""
Artificial Intelligence Overview

Artificial Intelligence (AI) refers to computer systems designed to 
perform tasks that typically require human intelligence. These tasks 
include visual perception, speech recognition, decision-making, and 
language translation.

AI can be categorized into:
1. Narrow AI: Systems designed for specific tasks (e.g., chess programs)
2. General AI: Systems with human-like cognitive abilities (theoretical)
3. Super AI: Systems that surpass human intelligence (hypothetical)

Current applications of AI include virtual assistants like Siri and 
Alexa, recommendation systems on Netflix and Amazon, and autonomous 
driving systems in Tesla vehicles.
    """, encoding='utf-8')
    
    # Sample Arabic document
    (data_dir / "ai_arabic.txt").write_text("""
الذكاء الاصطناعي في الحياة اليومية

يستخدم الذكاء الاصطناعي في العديد من التطبيقات اليومية:

المساعدات الافتراضية: مثل سيري وأليكسا التي تساعد في المهام اليومية
السيارات ذاتية القيادة: تستخدم الذكاء الاصطناعي للملاحة والسلامة
أنظمة التوصية: تقترح المحتوى بناءً على تفضيلاتك

فوائد الذكاء الاصطناعي تشمل زيادة الكفاءة، تحسين دقة القرارات، 
وأتمتة المهام المتكررة.
    """, encoding='utf-8')
    
    print("✅ Sample documents created\n")
    
    # Initialize RAG pipeline
    print("🔧 Initializing RAG system...")
    try:
        pipeline = RAGPipeline(data_directory=str(data_dir))
        print("✅ RAG system ready\n")
    except Exception as e:
        print(f"❌ Error initializing RAG system: {e}")
        print("\nPlease ensure all dependencies are installed:")
        print("  pip install -r requirements.txt")
        return
    
    # Test queries
    print("=" * 60)
    print("Testing English Query")
    print("=" * 60)
    
    question_en = "What are the categories of AI?"
    print(f"\n❓ Question: {question_en}\n")
    
    try:
        answer_en = pipeline.ask(question_en, language="en")
        print(answer_en)
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nMake sure your GEMINI_API_KEY is valid and you have internet connection")
        return
    
    print("\n" + "=" * 60)
    print("Testing Arabic Query")
    print("=" * 60)
    
    question_ar = "ما هي فوائد الذكاء الاصطناعي؟"
    print(f"\n❓ السؤال: {question_ar}\n")
    
    try:
        answer_ar = pipeline.ask(question_ar, language="ar")
        print(answer_ar)
    except Exception as e:
        print(f"❌ Error: {e}")
    
    print("\n" + "=" * 60)
    print("✅ Quick start completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Add your own documents to data/sample_documents/")
    print("2. Run examples.py for more advanced usage")
    print("3. Check README.md for full documentation")


if __name__ == "__main__":
    main()
