"""
Example usage of the Multilingual RAG system.
Demonstrates basic operations with English and Arabic documents.
"""
import os
from pathlib import Path

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src.rag_system import MultilingualRAG, RAGPipeline
from src.utils import setup_logging


def example_basic_usage():
    """Basic usage example."""
    print("=" * 60)
    print("Example 1: Basic RAG Usage")
    print("=" * 60)
    
    # Initialize RAG system
    rag = MultilingualRAG()
    
    # Create sample data directory
    data_dir = Path("data/sample_documents")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample documents
    sample_en = data_dir / "sample_english.txt"
    sample_en.write_text("""
Machine Learning and Artificial Intelligence

Machine learning is a subset of artificial intelligence that focuses on 
developing systems that can learn from and make decisions based on data. 
It has three main types: supervised learning, unsupervised learning, and 
reinforcement learning.

Supervised learning uses labeled data to train models. Common applications 
include image recognition, spam detection, and predictive analytics.

Deep learning is a specialized form of machine learning that uses neural 
networks with multiple layers. It has achieved remarkable success in areas 
like computer vision and natural language processing.
    """, encoding='utf-8')
    
    sample_ar = data_dir / "sample_arabic.txt"
    sample_ar.write_text("""
التعلم الآلي والذكاء الاصطناعي

التعلم الآلي هو مجموعة فرعية من الذكاء الاصطناعي يركز على تطوير 
أنظمة يمكنها التعلم من البيانات واتخاذ القرارات بناءً عليها. 
له ثلاثة أنواع رئيسية: التعلم الخاضع للإشراف، والتعلم غير الخاضع 
للإشراف، والتعلم المعزز.

يستخدم التعلم الخاضع للإشراف بيانات موسومة لتدريب النماذج. 
التطبيقات الشائعة تشمل التعرف على الصور، واكتشاف البريد المزعج، 
والتحليلات التنبؤية.

التعلم العميق هو شكل متخصص من التعلم الآلي يستخدم الشبكات العصبية 
مع طبقات متعددة. حقق نجاحاً ملحوظاً في مجالات مثل رؤية الكمبيوتر 
ومعالجة اللغة الطبيعية.
    """, encoding='utf-8')
    
    # Ingest documents
    print("\n📚 Ingesting documents...")
    rag.ingest_directory("data/sample_documents")
    
    # Query in English
    print("\n❓ Question (English): What is machine learning?")
    result_en = rag.query(
        "What is machine learning?",
        language="en",
        return_format="text"
    )
    print("\n" + result_en["formatted_response"])
    
    # Query in Arabic
    print("\n" + "=" * 60)
    print("❓ السؤال (عربي): ما هو التعلم العميق؟")
    result_ar = rag.query(
        "ما هو التعلم العميق؟",
        language="ar",
        return_format="text"
    )
    print("\n" + result_ar["formatted_response"])
    
    # Get system stats
    print("\n" + "=" * 60)
    print("📊 System Statistics")
    print("=" * 60)
    stats = rag.get_stats()
    print(f"Indexed documents: {stats['indexed_documents']}")
    print(f"Total chunks: {stats['vector_store']['total_chunks']}")
    print(f"Embedding model: {stats['embedding_model']}")
    print(f"Embedding dimension: {stats['embedding_dimension']}")


def example_simplified_pipeline():
    """Example using the simplified pipeline interface."""
    print("\n\n" + "=" * 60)
    print("Example 2: Simplified Pipeline")
    print("=" * 60)
    
    # Initialize pipeline with data directory
    pipeline = RAGPipeline(data_directory="data/sample_documents")
    
    # Ask questions directly
    print("\n❓ Question: What are the types of machine learning?")
    answer = pipeline.ask("What are the types of machine learning?")
    print("\n" + answer)


def example_table_processing():
    """Example with table data."""
    print("\n\n" + "=" * 60)
    print("Example 3: Table Processing")
    print("=" * 60)
    
    # Create sample CSV
    data_dir = Path("data/sample_documents")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    csv_file = data_dir / "sample_table.csv"
    csv_file.write_text("""Product,Price,Category
Laptop,1200,Electronics
Mouse,25,Electronics
Keyboard,75,Electronics
Chair,300,Furniture
Desk,450,Furniture
Monitor,350,Electronics""", encoding='utf-8')
    
    # Initialize and query
    rag = MultilingualRAG()
    rag.ingest_document(str(csv_file))
    
    print("\n❓ Question: What electronics are available and what are their prices?")
    result = rag.query(
        "What electronics are available and what are their prices?",
        return_format="text"
    )
    print("\n" + result["formatted_response"])


def example_mixed_language():
    """Example with mixed English-Arabic content."""
    print("\n\n" + "=" * 60)
    print("Example 4: Mixed Language Content")
    print("=" * 60)
    
    data_dir = Path("data/sample_documents")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    mixed_file = data_dir / "mixed_content.txt"
    mixed_file.write_text("""
Artificial Intelligence / الذكاء الاصطناعي

AI is transforming industries worldwide. الذكاء الاصطناعي يغير الصناعات في جميع أنحاء العالم.

Key applications include:
- Healthcare: Medical diagnosis and drug discovery
- Finance: Fraud detection and algorithmic trading
- Transportation: Autonomous vehicles

التطبيقات الرئيسية تشمل:
- الرعاية الصحية: التشخيص الطبي واكتشاف الأدوية
- المالية: كشف الاحتيال والتداول الخوارزمي
- النقل: المركبات ذاتية القيادة
    """, encoding='utf-8')
    
    rag = MultilingualRAG()
    rag.ingest_document(str(mixed_file))
    
    # Query in English
    print("\n❓ Question (English): What are AI applications in healthcare?")
    result_en = rag.query("What are AI applications in healthcare?", language="en")
    print("\n" + result_en["answer"])
    
    # Query in Arabic
    print("\n❓ السؤال (عربي): ما هي تطبيقات الذكاء الاصطناعي في المالية؟")
    result_ar = rag.query("ما هي تطبيقات الذكاء الاصطناعي في المالية؟", language="ar")
    print("\n" + result_ar["answer"])


def main():
    """Run all examples."""
    # Setup logging
    setup_logging(log_level="INFO")
    
    print("\n🚀 Multilingual RAG System - Examples\n")
    print("Note: Make sure you have set GEMINI_API_KEY in your .env file")
    print("=" * 60)
    
    try:
        # Run examples
        example_basic_usage()
        example_simplified_pipeline()
        example_table_processing()
        example_mixed_language()
        
        print("\n\n✅ All examples completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure:")
        print("1. You have installed all dependencies: pip install -r requirements.txt")
        print("2. You have set GEMINI_API_KEY in .env file")
        print("3. You have an active internet connection")
        raise


if __name__ == "__main__":
    main()
