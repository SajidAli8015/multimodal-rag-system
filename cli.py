#!/usr/bin/env python3
"""
Command-line interface for the Multilingual RAG system.
Provides easy access to common operations.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.rag_system import MultilingualRAG, RAGPipeline
from src.utils import setup_logging


def cmd_ingest(args):
    """Ingest documents command."""
    print(f"📚 Ingesting documents from: {args.path}")
    
    rag = MultilingualRAG()
    
    path = Path(args.path)
    if path.is_file():
        num_chunks = rag.ingest_document(str(path))
        print(f"✅ Ingested 1 document: {num_chunks} chunks created")
    elif path.is_dir():
        num_chunks = rag.ingest_directory(str(path), recursive=args.recursive)
        print(f"✅ Ingested directory: {num_chunks} chunks created")
    else:
        print(f"❌ Error: {args.path} is not a valid file or directory")
        sys.exit(1)
    
    # Show stats
    stats = rag.get_stats()
    print(f"\n📊 Statistics:")
    print(f"  Total chunks: {stats['vector_store']['total_chunks']}")
    print(f"  Embedding model: {stats['embedding_model']}")


def cmd_query(args):
    """Query command."""
    print(f"❓ Question: {args.question}\n")
    
    pipeline = RAGPipeline(data_directory=args.data_dir)
    answer = pipeline.ask(args.question, language=args.language)
    
    print(answer)


def cmd_interactive(args):
    """Interactive mode command."""
    print("🤖 Multilingual RAG - Interactive Mode")
    print("=" * 60)
    print("Type your questions (or 'exit' to quit)")
    print("Commands:")
    print("  /en - Switch to English")
    print("  /ar - Switch to Arabic")
    print("  /stats - Show system statistics")
    print("=" * 60 + "\n")
    
    pipeline = RAGPipeline(data_directory=args.data_dir)
    language = args.language
    
    while True:
        try:
            # Get input
            if language == "ar":
                question = input("📝 السؤال: ")
            else:
                question = input("📝 Question: ")
            
            # Check for commands
            if question.lower() in ['exit', 'quit', 'q']:
                print("👋 Goodbye!")
                break
            elif question == '/en':
                language = 'en'
                print("✅ Switched to English\n")
                continue
            elif question == '/ar':
                language = 'ar'
                print("✅ تم التبديل إلى العربية\n")
                continue
            elif question == '/stats':
                stats = pipeline.rag.get_stats()
                print(f"\n📊 System Statistics:")
                print(f"  Indexed documents: {stats['indexed_documents']}")
                print(f"  Total chunks: {stats['vector_store']['total_chunks']}")
                print(f"  Embedding model: {stats['embedding_model']}\n")
                continue
            
            if not question.strip():
                continue
            
            # Get answer
            answer = pipeline.ask(question, language=language)
            print(f"\n{answer}\n")
            print("-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


def cmd_stats(args):
    """Show statistics command."""
    rag = MultilingualRAG()
    stats = rag.get_stats()
    
    print("📊 System Statistics")
    print("=" * 60)
    print(f"Indexed documents: {stats['indexed_documents']}")
    print(f"Total chunks: {stats['vector_store']['total_chunks']}")
    print(f"Vector store type: {stats['vector_store']['backend']}")
    print(f"Embedding model: {stats['embedding_model']}")
    print(f"Embedding dimension: {stats['embedding_dimension']}")
    print("=" * 60)


def cmd_clear(args):
    """Clear vector store command."""
    import shutil
    from config import settings
    
    vector_store_path = Path(settings.vector_store_path)
    
    if not vector_store_path.exists():
        print("ℹ️  Vector store is already empty")
        return
    
    if not args.force:
        response = input(f"⚠️  This will delete all data in {vector_store_path}. Continue? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("❌ Cancelled")
            return
    
    try:
        shutil.rmtree(vector_store_path)
        print(f"✅ Cleared vector store: {vector_store_path}")
    except Exception as e:
        print(f"❌ Error clearing vector store: {e}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Multilingual RAG System CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest documents
  %(prog)s ingest data/documents/
  
  # Query the system
  %(prog)s query "What is AI?"
  
  # Interactive mode
  %(prog)s interactive
  
  # Show statistics
  %(prog)s stats
  
  # Clear vector store
  %(prog)s clear
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Ingest command
    ingest_parser = subparsers.add_parser('ingest', help='Ingest documents')
    ingest_parser.add_argument('path', help='Path to file or directory')
    ingest_parser.add_argument('--recursive', '-r', action='store_true',
                              help='Recursively search subdirectories')
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Query the system')
    query_parser.add_argument('question', help='Question to ask')
    query_parser.add_argument('--language', '-l', choices=['en', 'ar'],
                             help='Response language (auto-detect if not specified)')
    query_parser.add_argument('--data-dir', default='data/sample_documents',
                             help='Data directory (default: data/sample_documents)')
    
    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Interactive mode')
    interactive_parser.add_argument('--language', '-l', choices=['en', 'ar'], default='en',
                                   help='Initial language (default: en)')
    interactive_parser.add_argument('--data-dir', default='data/sample_documents',
                                   help='Data directory (default: data/sample_documents)')
    
    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Show system statistics')
    
    # Clear command
    clear_parser = subparsers.add_parser('clear', help='Clear vector store')
    clear_parser.add_argument('--force', '-f', action='store_true',
                             help='Skip confirmation prompt')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Setup logging
    setup_logging(log_level="INFO")
    
    # Execute command
    try:
        if args.command == 'ingest':
            cmd_ingest(args)
        elif args.command == 'query':
            cmd_query(args)
        elif args.command == 'interactive':
            cmd_interactive(args)
        elif args.command == 'stats':
            cmd_stats(args)
        elif args.command == 'clear':
            cmd_clear(args)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
