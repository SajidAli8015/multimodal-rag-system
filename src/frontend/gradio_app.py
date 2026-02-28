"""Gradio frontend for the Multilingual RAG system."""

import os
import json
import logging
import time
import gradio as gr
import requests
from pathlib import Path
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)


class RAGInterface:
    """Gradio interface for the RAG system."""
    
    def __init__(self, backend_url: str = "http://localhost:8000"):
        """Initialize the RAG interface."""
        self.backend_url = backend_url
        self.current_chunking_strategy = "structural"
        self.current_session_id = None  # Track current session
        
    def check_backend_health(self) -> bool:
        """Check if backend is available."""
        try:
            response = requests.get(f"{self.backend_url}/health", timeout=2)
            return response.status_code == 200
        except:
            return False
    
    def create_new_session(self, title: str = None):
        """Create a new chat session."""
        try:
            response = requests.post(
                f"{self.backend_url}/sessions",
                json={"title": title},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                self.current_session_id = data["session_id"]
                return self.current_session_id
            else:
                logger.error(f"Failed to create session: {response.text}")
                return None
        except Exception as e:
            logger.error(f"Error creating session: {e}")
            return None
    
    def load_session(self, session_id: str):
        """Load an existing chat session."""
        try:
            response = requests.get(
                f"{self.backend_url}/sessions/{session_id}",
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                self.current_session_id = session_id
                
                # Convert messages to Gradio chat format (messages format)
                history = []
                messages = data.get("messages", [])
                
                # Debug log
                logger.info(f"Loading session {session_id}: {len(messages)} messages")
                
                for msg in messages:
                    history.append({
                        "role": msg["role"],
                        "content": msg["content"]
                    })
                    logger.info(f"Added message: role={msg['role']}, content_length={len(msg['content'])}")
                
                return history, data.get("title", "Untitled")
            else:
                logger.error(f"Failed to load session: {response.text}")
                return [], "Error loading session"
        except Exception as e:
            logger.error(f"Error loading session: {e}")
            return [], "Error loading session"
    
    def list_sessions(self):
        """List all chat sessions."""
        try:
            response = requests.get(
                f"{self.backend_url}/sessions",
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                sessions = data.get("sessions", [])
                # Return list of tuples: (display_name, session_id)
                return [(f"{s.get('title', 'Untitled')} ({s.get('message_count', 0)} msgs)", 
                        s.get('session_id')) 
                        for s in sessions]
            else:
                logger.error(f"Failed to list sessions: {response.text}")
                return []
        except Exception as e:
            logger.error(f"Error listing sessions: {e}")
            return []
    
    def delete_session(self, session_id: str):
        """Delete a chat session."""
        try:
            response = requests.delete(
                f"{self.backend_url}/sessions/{session_id}",
                timeout=10
            )
            if response.status_code == 200:
                if self.current_session_id == session_id:
                    self.current_session_id = None
                return True
            else:
                logger.error(f"Failed to delete session: {response.text}")
                return False
        except Exception as e:
            logger.error(f"Error deleting session: {e}")
            return False
    
    def upload_document(
        self,
        file,
        chunking_strategy: str,
        process_images: bool = True,
        progress=gr.Progress()
    ) -> str:
        """
        Upload and ingest a document.
        
        Args:
            file: Uploaded file object
            chunking_strategy: Strategy to use for chunking
            process_images: Enable Gemini Vision for image OCR and understanding
            progress: Gradio progress tracker
            
        Returns:
            Status message
        """
        if file is None:
            return "⚠️ Please select a file to upload."
        
        # Check backend health
        if not self.check_backend_health():
            return "❌ Backend is not running!\n\nPlease start the backend server first:\n  python run_backend.py"
        
        try:
            progress(0, desc="Initializing...")
            self.current_chunking_strategy = chunking_strategy
            
            # Get file path
            file_path = file.name if hasattr(file, 'name') else str(file)
            file_name = Path(file_path).name
            
            progress(0.3, desc=f"Processing {file_name}...")
            
            # Upload to backend API
            with open(file_path, 'rb') as f:
                files = {'file': (file_name, f)}
                params = {
                    'chunking_strategy': chunking_strategy,
                    'process_images': process_images
                }
                response = requests.post(
                    f"{self.backend_url}/documents/upload",
                    files=files,
                    params=params,
                    timeout=600  # 10 minutes for image processing
                )
            
            progress(1.0, desc="Complete!")
            
            if response.status_code == 200:
                data = response.json()
                if data.get('success'):
                    num_chunks = data.get('chunks_created', 0)
                    images_processed = data.get('images_processed', 0)
                    
                    message = f"✅ Successfully ingested '{file_name}'\n📄 Created {num_chunks} chunks\n🔧 Strategy: {chunking_strategy}"
                    
                    if process_images and images_processed > 0:
                        message += f"\n🖼️ Processed {images_processed} images with OCR"
                    elif process_images:
                        message += "\n📝 No images found in document"
                    
                    return message
                else:
                    return f"⚠️ {data.get('message', 'Upload failed')}"
            else:
                error = response.json().get('detail', 'Unknown error')
                return f"❌ Error: {error}"
                
        except requests.exceptions.ConnectionError:
            return "❌ Cannot connect to backend!\n\nPlease start the backend server first:\n  python run_backend.py"
        except Exception as e:
            return f"❌ Error: {str(e)}"
    
    def query_rag(
        self,
        message: str,
        history: List[Tuple[str, str]],
        language: str,
        top_k: int,
    ):
        """
        Process a query through the RAG system with WebSocket streaming.
        
        Args:
            message: User's question
            history: Chat history
            language: Language selection
            top_k: Number of chunks to retrieve
            
        Yields:
            Generated answer chunks with citations (for streaming display)
        """
        if not message.strip():
            yield "⚠️ Please enter a question."
            return
        
        # Check backend health
        if not self.check_backend_health():
            yield "❌ Backend is not running!\n\nPlease start the backend server first:\n  python run_backend.py"
            return
        
        # Auto-create a session if none exists
        if not self.current_session_id:
            session_title = message[:50] + "..." if len(message) > 50 else message
            new_session_id = self.create_new_session(session_title)
            if new_session_id:
                logger.info(f"Auto-created session: {new_session_id}")
            else:
                logger.warning("Failed to auto-create session, messages won't be saved")
        
        try:
            # Log which session we're querying with
            logger.info(f"Querying with session_id: {self.current_session_id}")
            logger.info(f"Question: {message[:50]}...")
            
            # Use WebSocket for streaming
            import websocket
            import json
            import threading
            from queue import Queue, Empty
            
            # Convert backend URL from http to ws
            ws_url = self.backend_url.replace("http://", "ws://").replace("https://", "wss://")
            ws_url = f"{ws_url}/ws/query"
            
            # Queue to pass messages from WebSocket thread to generator
            message_queue = Queue()
            accumulated_answer = ""
            sources = []
            
            def on_message(ws, raw_message):
                try:
                    data = json.loads(raw_message)
                    message_queue.put(data)
                except Exception as e:
                    logger.error(f"Error processing message: {e}")
                    message_queue.put({"type": "error", "message": str(e)})
            
            def on_error(ws, error):
                logger.error(f"WebSocket error: {error}")
                message_queue.put({"type": "error", "message": str(error)})
            
            def on_close(ws, close_status_code, close_msg):
                logger.info("WebSocket connection closed")
                message_queue.put({"type": "close"})
            
            def on_open(ws):
                # Send query request
                request_data = {
                    "question": message,
                    "language": language.lower(),
                    "top_k": top_k,
                    "session_id": self.current_session_id
                }
                ws.send(json.dumps(request_data))
            
            # Create WebSocket connection
            ws = websocket.WebSocketApp(
                ws_url,
                on_open=on_open,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close
            )
            
            # Run WebSocket in a separate thread
            ws_thread = threading.Thread(target=ws.run_forever)
            ws_thread.daemon = True
            ws_thread.start()
            
            # Stream response to UI by processing queue
            stream_complete = False
            while not stream_complete:
                try:
                    # Get message from queue with timeout
                    data = message_queue.get(timeout=0.1)
                    
                    if data.get('type') == 'metadata':
                        sources = data.get('sources', [])
                        logger.info(f"Received metadata with {len(sources)} sources")
                    
                    elif data.get('type') == 'content':
                        text_chunk = data.get('text', '')
                        accumulated_answer += text_chunk
                        # Yield immediately for streaming effect
                        yield accumulated_answer
                    
                    elif data.get('type') == 'done':
                        logger.info("Stream completed")
                        stream_complete = True
                    
                    elif data.get('type') == 'error':
                        error_message = data.get('message', 'Unknown error')
                        yield f"❌ Error: {error_message}"
                        return
                    
                    elif data.get('type') == 'close':
                        stream_complete = True
                
                except Empty:
                    # Continue waiting for messages
                    continue
            
            # Add final response with collapsible citations
            if sources:
                final_answer = accumulated_answer
                final_answer += "\n\n---\n\n"
                final_answer += "<details>\n"
                final_answer += f"<summary><b>📚 View Sources & References ({len(sources)} sources)</b></summary>\n\n"
                
                for i, source_info in enumerate(sources, 1):
                    metadata = source_info.get("metadata", {})
                    source_file = metadata.get("source", "Unknown")
                    page = metadata.get("page")
                    score = source_info.get("similarity", 0)
                    excerpt = source_info.get("text", "")
                    
                    final_answer += f"<details>\n"
                    final_answer += f"<summary><b>[{i}] 📄 {Path(source_file).name}</b>"
                    if page:
                        final_answer += f" • Page {page}"
                    final_answer += f" • Relevance: {score:.1%}</summary>\n\n"
                    final_answer += f"**Excerpt:**\n\n"
                    final_answer += f"> {excerpt}\n\n"
                    final_answer += f"</details>\n\n"
                
                final_answer += "</details>"
                yield final_answer
            
        except ImportError:
            yield "❌ WebSocket library not installed. Install with: pip install websocket-client"
            return
        except Exception as e:
            yield f"❌ Error: {str(e)}"
    
    def list_documents(self) -> str:
        """
        List all ingested documents.
        
        Returns:
            Formatted list of documents
        """
        # Check backend health
        if not self.check_backend_health():
            return "❌ Backend is not running!\n\nPlease start the backend server first:\n  python run_backend.py"
        
        try:
            # Call backend API
            response = requests.get(f"{self.backend_url}/documents", timeout=10)
            response.raise_for_status()
            data = response.json()
            
            documents = data.get("documents", [])
            
            if not documents:
                return "📭 No documents ingested yet."
            
            # Format output
            output = f"📚 **Total Documents:** {data.get('total_count', len(documents))}\n\n"
            for doc in documents:
                filename = Path(doc.get("filename", "Unknown")).name
                output += f"📄 **{filename}**\n"
                output += f"   • Chunks: {doc.get('chunk_count', 0)}\n"
                strategy = doc.get('chunking_strategy', 'unknown')
                if strategy == 'unknown':
                    strategy = 'legacy (re-upload for strategy info)'
                output += f"   • Strategy: {strategy}\n"
                output += f"   • ID: {doc.get('doc_id', 'N/A')}\n\n"
            
            return output
            
        except requests.exceptions.ConnectionError:
            return "❌ Cannot connect to backend!\n\nPlease start the backend server first:\n  python run_backend.py"
        except Exception as e:
            return f"❌ Error: {str(e)}"
    
    def clear_database(self) -> str:
        """
        Clear all documents from the database.
        
        Returns:
            Status message
        """
        # Check backend health
        if not self.check_backend_health():
            return "❌ Backend is not running!\n\nPlease start the backend server first:\n  python run_backend.py"
        
        try:
            # Call backend API to clear all documents
            response = requests.delete(f"{self.backend_url}/documents", timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if data.get("success"):
                return f"🗑️ {data.get('message', 'Database cleared successfully')}"
            else:
                return f"⚠️ {data.get('message', 'Failed to clear database')}"
            
        except requests.exceptions.ConnectionError:
            return "❌ Cannot connect to backend!\n\nPlease start the backend server first:\n  python run_backend.py"
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                return "❌ Clear endpoint not found. Please update the backend."
            return f"❌ HTTP Error: {str(e)}"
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
        title="Multilingual & Multimodal RAG System",
    ) as demo:
        gr.Markdown(
            """
            # 🤖 Multilingual & Multimodal RAG Assistant
    
            Ask questions about your documents (text **and images**) in **English** or **Arabic** (العربية)
            
            ### Features:
            - 📄 Support for PDF, DOCX, PPTX, HTML, CSV, Excel, Markdown
            - 🖼️ Multimodal RAG: understands **text + images** (charts, diagrams, screenshots)
            - 🔍 OCR & Vision: extracts text from **scanned pages** and embedded visuals
            - 🌍 Multilingual: English + Arabic
            - 🔧 Multiple chunking strategies (structural, legal, recursive, fixed)
            - 📚 Automatic citation of sources
            - 💾 Persistent chat sessions with conversation memory
            """
        )
        
        with gr.Tabs():
            # Chat Tab with Session Management
            with gr.Tab("💬 Chat"):
                with gr.Row():
                    # Left sidebar for sessions (collapsible)
                    with gr.Column(scale=1, min_width=280):
                        with gr.Accordion("💬 Chat Sessions", open=True):
                            new_session_btn = gr.Button("➕ New Chat", variant="primary", size="lg")
                            refresh_sessions_btn = gr.Button("🔄 Refresh", size="sm")
                            
                            gr.Markdown("---\n**📚 Your Sessions**")
                            
                            # Session list as Radio buttons (clickable list)
                            session_radio = gr.Radio(
                                choices=[],
                                label="",
                                interactive=True,
                                show_label=False
                            )
                            
                            gr.Markdown("---")
                            
                            view_history_btn = gr.Button("📜 View Full History", size="sm", variant="secondary")
                            delete_session_btn = gr.Button("🗑️ Delete Selected", variant="stop", size="sm")
                            
                            gr.Markdown("---")
                            
                            session_status = gr.Textbox(
                                label="📊 Status",
                                lines=5,
                                value="No active session\n\nClick 'New Chat' to start!",
                                interactive=False,
                                show_label=True
                            )
                    
                    # Main chat area (must be in same Row)
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            height=550,
                            placeholder="👋 Welcome! Start a new chat or load an existing session from the sidebar.",
                            show_label=False,
                            sanitize_html=False,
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
                                maximum=20,
                                value=10,
                                step=1,
                                label="Chunks to Retrieve",
                                scale=1,
                            )
                        
                        # Examples: [message, language, top_k]
                        example_questions = [
                            ["What is artificial intelligence?", "Auto", 10],
                            ["Explain machine learning in simple terms", "Auto", 10],
                            ["ما هو الذكاء الاصطناعي؟", "Auto", 10],
                            ["اشرح التعلم الآلي بطريقة بسيطة", "Auto", 5],
                        ]
                        
                        # Note: Gradio ChatInterface may buffer generator responses
                        # For true real-time streaming, the generator must yield frequently
                        chat_interface = gr.ChatInterface(
                            fn=interface.query_rag,
                            chatbot=chatbot,
                            additional_inputs=[language, top_k],
                            examples=example_questions,
                        )
                
                # Session management event handlers
                def create_new_session_handler():
                    session_id = interface.create_new_session()
                    if session_id:
                        sessions = interface.list_sessions()
                        logger.info(f"Created new session: {session_id}, current_session_id is now: {interface.current_session_id}")
                        # Return None to clear ChatInterface history completely
                        return (
                            None,  # Clear chatbot by returning None
                            f"✅ New session created!\n🆔 {session_id[:16]}...\n\n💡 Start chatting below",
                            gr.update(choices=sessions, value=session_id),  # Update radio with new session selected
                        )
                    else:
                        return None, "❌ Failed to create session\n\n⚠️ Check if backend is running", gr.update()
                
                def refresh_sessions_handler():
                    sessions = interface.list_sessions()
                    current_session = interface.current_session_id
                    return gr.update(choices=sessions, value=current_session)
                
                def load_session_from_radio(selected_value):
                    """Auto-load session when clicked in radio list - only sets session_id."""
                    if not selected_value:
                        return "⚠️ No session selected"
                    
                    # selected_value is a tuple (display_name, session_id) from Radio choices
                    session_id = selected_value[1] if isinstance(selected_value, tuple) else selected_value
                    
                    logger.info(f"Activating session: {session_id}")
                    history, title = interface.load_session(session_id)
                    logger.info(f"Session activated: {session_id}, current_session_id is now: {interface.current_session_id}")
                    logger.info(f"Session has {len(history)} messages")
                    
                    if title == "Error loading session":
                        return f"❌ Failed to load session\n🆔 {session_id[:16]}..."
                    
                    # Only return status - don't modify chatbot to avoid conflict with ChatInterface
                    return f"✅ Session activated: {title}\n📊 {len(history)} messages in history\n🆔 {session_id[:16]}...\n\n💡 Click 'View Full History' to see old messages"
                
                def view_history_handler():
                    """Load full history into chatbot for viewing with citations."""
                    if not interface.current_session_id:
                        return None, "⚠️ No session active. Please select a session first."
                    
                    # Get full session data including sources
                    try:
                        response = requests.get(
                            f"{interface.backend_url}/sessions/{interface.current_session_id}",
                            timeout=10
                        )
                        if response.status_code != 200:
                            return None, "❌ Failed to load session"
                        
                        session_data = response.json()
                        messages = session_data.get("messages", [])
                        title = session_data.get("title", "Untitled")
                        
                        logger.info(f"Viewing history for session: {interface.current_session_id}, {len(messages)} messages")
                        
                        if not messages:
                            return (
                                None,
                                f"📭 No messages in this session yet\n🆔 {interface.current_session_id[:16]}..."
                            )
                        
                        # Format messages with citations for display
                        formatted_history = []
                        for msg in messages:
                            formatted_msg = {
                                "role": msg["role"],
                                "content": msg["content"]
                            }
                            
                            # Add collapsible citations for assistant messages
                            if msg["role"] == "assistant" and msg.get("sources"):
                                sources = msg["sources"]
                                content = msg["content"]
                                
                                # Add collapsible sources
                                content += "\n\n---\n\n"
                                content += "<details>\n"
                                content += f"<summary><b>📚 View Sources & References ({len(sources)} sources)</b></summary>\n\n"
                                
                                for i, source in enumerate(sources, 1):
                                    source_file = source.get("source", "Unknown")
                                    page = source.get("page")
                                    text_excerpt = source.get("text", "")[:200]
                                    
                                    content += f"<details>\n"
                                    content += f"<summary><b>[{i}] 📄 {Path(source_file).name}</b>"
                                    if page:
                                        content += f" • Page {page}"
                                    content += f"</summary>\n\n"
                                    content += f"**Excerpt:**\n\n"
                                    content += f"> {text_excerpt}...\n\n"
                                    content += f"</details>\n\n"
                                
                                content += "</details>"
                                formatted_msg["content"] = content
                            
                            formatted_history.append(formatted_msg)
                        
                        return (
                            formatted_history,
                            f"📜 Viewing history: {title}\n📊 {len(messages)} messages\n🆔 {interface.current_session_id[:16]}..."
                        )
                    except Exception as e:
                        logger.error(f"Error loading history: {e}")
                        return None, f"❌ Error loading history: {str(e)}"
                
                def delete_session_handler(selected_value):
                    if not selected_value:
                        return "⚠️ No session selected", gr.update()
                    
                    # selected_value is a tuple (display_name, session_id) from Radio choices
                    # We need to extract just the session_id
                    session_id = selected_value[1] if isinstance(selected_value, tuple) else selected_value
                    
                    logger.info(f"Attempting to delete session: {session_id}")
                    success = interface.delete_session(session_id)
                    if success:
                        sessions = interface.list_sessions()
                        return (
                            f"✅ Session deleted\n🆔 {session_id[:16]}...",
                            gr.update(choices=sessions, value=None)
                        )
                    else:
                        return "❌ Failed to delete session", gr.update()
                
                # Connect event handlers
                new_session_btn.click(
                    fn=create_new_session_handler,
                    outputs=[chatbot, session_status, session_radio]
                )
                
                refresh_sessions_btn.click(
                    fn=refresh_sessions_handler,
                    outputs=[session_radio]
                )
                
                # Auto-load when session is selected from radio
                session_radio.change(
                    fn=load_session_from_radio,
                    inputs=[session_radio],
                    outputs=[session_status]
                )
                
                # View full history button
                view_history_btn.click(
                    fn=view_history_handler,
                    outputs=[chatbot, session_status]
                )
                
                delete_session_btn.click(
                    fn=delete_session_handler,
                    inputs=[session_radio],
                    outputs=[session_status, session_radio]
                )
                
                # Auto-refresh sessions on load
                demo.load(
                    fn=refresh_sessions_handler,
                    outputs=[session_radio]
                )
            
            # Upload Tab
            with gr.Tab("📤 Upload Documents"):
                with gr.Row():
                    with gr.Column():
                        file_upload = gr.File(
                            label="Select Document",
                            file_types=[".pdf", ".docx", ".doc", ".pptx", ".html", ".csv", ".xlsx", ".md", ".txt"],
                        )
                        chunking_strategy = gr.Dropdown(
                            choices=["structural", "legal", "recursive", "fixed_size"],
                            value="structural",
                            label="Chunking Strategy",
                            info="Structural: Best for most documents | Legal: For contracts/agreements | Recursive: Adaptive | Fixed: Simple splitting",
                        )
                        process_images_checkbox = gr.Checkbox(
                            value=True,
                            label="🖼️ Process Images (OCR & Understanding)",
                            info="Enable Gemini Vision to extract and understand images, charts, and diagrams",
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
                    inputs=[file_upload, chunking_strategy, process_images_checkbox],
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
            - Vision/OCR: `Gemini Vision` (image OCR + understanding)
            - Vector Store: `ChromaDB`
            - 💾 **Persistent Sessions**: Chat history saved across restarts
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
