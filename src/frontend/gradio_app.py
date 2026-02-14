"""Gradio frontend for the Multilingual RAG system."""

import os
import gradio as gr
from pathlib import Path
from typing import List, Tuple, Optional

from src.rag_system import MultilingualRAG


class RAGInterface:
    """Gradio interface for the RAG system."""
    
    def __init__(self):
        """Initialize the RAG interface."""
        self.rag_system: Optional[MultilingualRAG] = None
        self.current_chunking_strategy = "structural"
        
    def get_rag_system(self) -> MultilingualRAG:
        """Get or initialize the RAG system."""
        if self.rag_system is None or self.rag_system.chunking_strategy != self.current_chunking_strategy:
            self.rag_system = MultilingualRAG(chunking_strategy=self.current_chunking_strategy)
        return self.rag_system
    
    def upload_document(
        self,
        file,
        chunking_strategy: str,
        progress=gr.Progress()
    ) -> str:
        """
        Upload and ingest a document.
        
        Args:
            file: Uploaded file object
            chunking_strategy: Strategy to use for chunking
            progress: Gradio progress tracker
            
        Returns:
            Status message
        """
        if file is None:
            return "⚠️ Please select a file to upload."
        
        try:
            progress(0, desc="Initializing...")
            self.current_chunking_strategy = chunking_strategy
            rag = self.get_rag_system()
            
            # Get file path
            file_path = file.name if hasattr(file, 'name') else str(file)
            file_name = Path(file_path).name
            
            progress(0.3, desc=f"Processing {file_name}...")
            
            # Ingest document (returns number of chunks created)
            num_chunks = rag.ingest_document(file_path)
            
            progress(1.0, desc="Complete!")
            
            if num_chunks > 0:
                return f"✅ Successfully ingested '{file_name}'\n📄 Created {num_chunks} chunks\n🔧 Strategy: {chunking_strategy}"
            else:
                return f"⚠️ Document '{file_name}' was already ingested (duplicate detected)"
                
        except Exception as e:
            return f"❌ Error: {str(e)}"
    
    def query_rag(
        self,
        message: str,
        history: List[Tuple[str, str]],
        language: str,
        top_k: int,
    ) -> str:
        """
        Process a query through the RAG system.
        
        Args:
            message: User's question
            history: Chat history
            language: Language selection
            top_k: Number of chunks to retrieve
            
        Returns:
            Generated answer with citations
        """
        if not message.strip():
            return "⚠️ Please enter a question."
        
        try:
            rag = self.get_rag_system()
            
            # Process query
            result = rag.query(
                question=message,
                language=language.lower(),
                top_k=top_k,
            )
            
            # Format response with enhanced citations
            answer = result["answer"]
            sources = result.get("sources", [])
            
            # Replace generic [Source N] with inline citations
            for i, source_info in enumerate(sources, 1):
                source_file = Path(source_info.get("source_file", "Unknown")).stem
                page_info = f", p.{source_info.get('page')}" if source_info.get('page') else ""
                inline_citation = f"[{source_file}{page_info}]"
                answer = answer.replace(f"[Source {i}]", inline_citation)
            
            # Add collapsible detailed sources section
            if sources:
                answer += "\n\n---\n\n"
                answer += "<details>\n"
                answer += f"<summary><b>📚 View Sources & References ({len(sources)} sources)</b></summary>\n\n"
                
                for i, source_info in enumerate(sources, 1):
                    source_file = source_info.get("source_file", "Unknown")
                    page = source_info.get("page")
                    score = source_info.get("score", 0)
                    excerpt = source_info.get("text", "")
                    
                    # Each source in a nested collapsible
                    answer += f"<details>\n"
                    answer += f"<summary><b>[{i}] 📄 {Path(source_file).name}</b>"
                    if page:
                        answer += f" • Page {page}"
                    answer += f" • Relevance: {score:.1%}</summary>\n\n"
                    answer += f"**Excerpt:**\n\n"
                    answer += f"> {excerpt}\n\n"
                    answer += f"</details>\n\n"
                
                answer += "</details>"
            
            return answer
            
        except Exception as e:
            return f"❌ Error: {str(e)}"
    
    def list_documents(self) -> str:
        """
        List all ingested documents.
        
        Returns:
            Formatted list of documents
        """
        try:
            rag = self.get_rag_system()
            collection = rag.vector_store.collection
            
            results = collection.get(include=["metadatas"])
            
            if not results.get("metadatas"):
                return "📭 No documents ingested yet."
            
            # Get unique documents
            doc_map = {}
            for metadata in results["metadatas"]:
                doc_id = metadata.get("doc_id")
                if doc_id and doc_id not in doc_map:
                    strategy = metadata.get("chunking_strategy", "legacy (re-upload for strategy info)")
                    doc_map[doc_id] = {
                        "source": Path(metadata.get("source", "Unknown")).name,
                        "chunks": 1,
                        "strategy": strategy,
                    }
                elif doc_id:
                    doc_map[doc_id]["chunks"] += 1
            
            # Format output
            output = f"📚 **Total Documents:** {len(doc_map)}\n\n"
            for doc_id, info in doc_map.items():
                output += f"📄 **{info['source']}**\n"
                output += f"   • Chunks: {info['chunks']}\n"
                output += f"   • Strategy: {info['strategy']}\n"
                output += f"   • ID: {doc_id}\n\n"
            
            return output
            
        except Exception as e:
            return f"❌ Error: {str(e)}"
    
    def clear_database(self) -> str:
        """
        Clear all documents from the database.
        
        Returns:
            Status message
        """
        try:
            rag = self.get_rag_system()
            collection = rag.vector_store.collection
            
            # Get count before deletion
            count_before = collection.count()
            
            if count_before == 0:
                return "ℹ️ Database is already empty."
            
            # Delete all documents
            results = collection.get()
            if results.get("ids"):
                collection.delete(ids=results["ids"])
            
            return f"🗑️ Successfully cleared database\n📊 Removed {count_before} chunks"
            
        except Exception as e:
            return f"❌ Error: {str(e)}"


def create_interface() -> gr.Blocks:
    """
    Create the Gradio interface.
    
    Returns:
        Gradio Blocks interface
    """
    interface = RAGInterface()
    
    with gr.Blocks(
        title="Multilingual RAG System",
    ) as demo:
        gr.Markdown(
            """
            # 🤖 Multilingual RAG Assistant
            
            Ask questions about your documents in **English** or **Arabic** (العربية)
            
            ### Features:
            - 📄 Support for PDF, DOCX, PPTX, HTML, CSV, Excel, Markdown
            - 🌍 Multilingual: English + Arabic
            - 🔧 Multiple chunking strategies (structural, legal, recursive, fixed)
            - 📚 Automatic citation of sources
            """
        )
        
        with gr.Tabs():
            # Chat Tab
            with gr.Tab("💬 Chat"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            height=500,
                            placeholder="Upload documents and ask questions...",
                            show_label=False,
                        )
                        with gr.Row():
                            language = gr.Dropdown(
                                choices=["Auto", "English", "Arabic"],
                                value="Auto",
                                label="Language",
                                scale=1,
                            )
                            top_k = gr.Slider(
                                minimum=1,
                                maximum=10,
                                value=3,
                                step=1,
                                label="Chunks to Retrieve",
                                scale=1,
                            )
                
                # Examples: [message, language, top_k]
                example_questions = [
                    ["What is artificial intelligence?", "Auto", 3],
                    ["Explain machine learning in simple terms", "Auto", 3],
                    ["ما هو الذكاء الاصطناعي؟", "Auto", 3],
                    ["اشرح التعلم الآلي بطريقة بسيطة", "Auto", 3],
                ]
                
                chat_interface = gr.ChatInterface(
                    fn=interface.query_rag,
                    chatbot=chatbot,
                    additional_inputs=[language, top_k],
                    examples=example_questions,
                )
            
            # Upload Tab
            with gr.Tab("📤 Upload Documents"):
                with gr.Row():
                    with gr.Column():
                        file_upload = gr.File(
                            label="Select Document",
                            file_types=[".pdf", ".docx", ".pptx", ".html", ".csv", ".xlsx", ".md"],
                        )
                        chunking_strategy = gr.Dropdown(
                            choices=["structural", "legal", "recursive", "fixed_size"],
                            value="structural",
                            label="Chunking Strategy",
                            info="Structural: Best for most documents | Legal: For contracts/agreements | Recursive: Adaptive | Fixed: Simple splitting",
                        )
                        upload_btn = gr.Button("📤 Upload & Ingest", variant="primary", size="lg")
                        
                    with gr.Column():
                        upload_output = gr.Textbox(
                            label="Status",
                            placeholder="Upload status will appear here...",
                            lines=10,
                        )
                
                upload_btn.click(
                    fn=interface.upload_document,
                    inputs=[file_upload, chunking_strategy],
                    outputs=upload_output,
                )
            
            # Manage Tab
            with gr.Tab("📚 Manage Documents"):
                with gr.Row():
                    with gr.Column():
                        list_btn = gr.Button("📋 List All Documents", size="lg")
                        clear_btn = gr.Button("🗑️ Clear Database", variant="stop", size="lg")
                        
                        gr.Markdown(
                            """
                            ### ⚠️ Warning
                            Clearing the database will **permanently delete** all documents and cannot be undone!
                            """
                        )
                    
                    with gr.Column():
                        manage_output = gr.Textbox(
                            label="Documents",
                            placeholder="Document list will appear here...",
                            lines=20,
                        )
                
                list_btn.click(
                    fn=interface.list_documents,
                    outputs=manage_output,
                )
                
                clear_btn.click(
                    fn=interface.clear_database,
                    outputs=manage_output,
                )
        
        gr.Markdown(
            """
            ---
            ### 📖 Documentation
            - **Structural**: Best for technical docs, reports, manuals (preserves headings/sections)
            - **Legal**: Optimized for legal documents (preserves articles, clauses, cross-references)
            - **Recursive**: Adaptive splitting for mixed content
            - **Fixed Size**: Simple sentence-aware chunking
            
            ### 🔧 System Info
            - Embedding Model: `intfloat/multilingual-e5-large`
            - LLM: `Google Gemini 2.5 Flash`
            - Vector Store: `ChromaDB`
            """
        )
    
    return demo


def launch(share: bool = False, server_port: int = 7860):
    """
    Launch the Gradio interface.
    
    Args:
        share: Whether to create a public share link
        server_port: Port to run the server on
    """
    demo = create_interface()
    demo.launch(
        share=share,
        server_port=server_port,
        server_name="0.0.0.0",
    )


if __name__ == "__main__":
    launch()
