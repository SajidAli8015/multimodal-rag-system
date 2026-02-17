"""
Chat session management with persistent storage.
"""
import sqlite3
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class ChatMessage:
    """Represents a single message in a chat."""
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: str
    sources: List[Dict[str, Any]] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class ChatSession:
    """Represents a chat session."""
    session_id: str
    title: str
    created_at: str
    updated_at: str
    messages: List[ChatMessage]
    metadata: Dict[str, Any] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            'session_id': self.session_id,
            'title': self.title,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'messages': [msg.to_dict() for msg in self.messages],
            'metadata': self.metadata or {}
        }


class ChatSessionManager:
    """Manages chat sessions with SQLite persistence."""
    
    def __init__(self, db_path: str = "./data/chat_sessions.db"):
        """
        Initialize the session manager.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
        logger.info(f"Chat session manager initialized with database: {db_path}")
    
    def _init_database(self):
        """Initialize the database schema."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Create sessions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata TEXT
                )
            """)
            
            # Create messages table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    sources TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                )
            """)
            
            # Create index for faster queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_session_messages 
                ON messages(session_id, timestamp)
            """)
            
            conn.commit()
    
    def create_session(self, title: str = None) -> ChatSession:
        """
        Create a new chat session.
        
        Args:
            title: Optional title for the session
            
        Returns:
            ChatSession object
        """
        session_id = self._generate_session_id()
        now = datetime.now().isoformat()
        
        if not title:
            title = f"Chat {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO sessions (session_id, title, created_at, updated_at, metadata)
                VALUES (?, ?, ?, ?, ?)
            """, (session_id, title, now, now, json.dumps({})))
            conn.commit()
        
        logger.info(f"Created new session: {session_id} - {title}")
        return ChatSession(
            session_id=session_id,
            title=title,
            created_at=now,
            updated_at=now,
            messages=[],
            metadata={}
        )
    
    def get_session(self, session_id: str) -> Optional[ChatSession]:
        """
        Get a chat session by ID.
        
        Args:
            session_id: Session identifier
            
        Returns:
            ChatSession object or None if not found
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Get session info
            cursor.execute("""
                SELECT session_id, title, created_at, updated_at, metadata
                FROM sessions
                WHERE session_id = ?
            """, (session_id,))
            
            row = cursor.fetchone()
            if not row:
                return None
            
            session_id, title, created_at, updated_at, metadata_json = row
            
            # Get messages
            cursor.execute("""
                SELECT role, content, timestamp, sources
                FROM messages
                WHERE session_id = ?
                ORDER BY timestamp ASC
            """, (session_id,))
            
            messages = []
            for msg_row in cursor.fetchall():
                role, content, timestamp, sources_json = msg_row
                sources = json.loads(sources_json) if sources_json else None
                messages.append(ChatMessage(
                    role=role,
                    content=content,
                    timestamp=timestamp,
                    sources=sources
                ))
            
            return ChatSession(
                session_id=session_id,
                title=title,
                created_at=created_at,
                updated_at=updated_at,
                messages=messages,
                metadata=json.loads(metadata_json) if metadata_json else {}
            )
    
    def add_message(
        self, 
        session_id: str, 
        role: str, 
        content: str,
        sources: List[Dict[str, Any]] = None
    ) -> ChatMessage:
        """
        Add a message to a session.
        
        Args:
            session_id: Session identifier
            role: 'user' or 'assistant'
            content: Message content
            sources: Optional list of sources for assistant messages
            
        Returns:
            ChatMessage object
        """
        timestamp = datetime.now().isoformat()
        sources_json = json.dumps(sources) if sources else None
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Add message
            cursor.execute("""
                INSERT INTO messages (session_id, role, content, timestamp, sources)
                VALUES (?, ?, ?, ?, ?)
            """, (session_id, role, content, timestamp, sources_json))
            
            # Update session updated_at
            cursor.execute("""
                UPDATE sessions
                SET updated_at = ?
                WHERE session_id = ?
            """, (timestamp, session_id))
            
            # Update title if this is the first user message
            cursor.execute("""
                SELECT COUNT(*) FROM messages WHERE session_id = ?
            """, (session_id,))
            message_count = cursor.fetchone()[0]
            
            if message_count == 1 and role == 'user':
                # Use first user message as title (truncated)
                title = content[:50] + "..." if len(content) > 50 else content
                cursor.execute("""
                    UPDATE sessions
                    SET title = ?
                    WHERE session_id = ?
                """, (title, session_id))
            
            conn.commit()
        
        return ChatMessage(
            role=role,
            content=content,
            timestamp=timestamp,
            sources=sources
        )
    
    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        List all chat sessions.
        
        Args:
            limit: Maximum number of sessions to return
            
        Returns:
            List of session summaries
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT s.session_id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) as message_count
                FROM sessions s
                LEFT JOIN messages m ON s.session_id = m.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                LIMIT ?
            """, (limit,))
            
            sessions = []
            for row in cursor.fetchall():
                sessions.append({
                    'session_id': row[0],
                    'title': row[1],
                    'created_at': row[2],
                    'updated_at': row[3],
                    'message_count': row[4]
                })
            
            return sessions
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a chat session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if deleted, False if not found
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            deleted = cursor.rowcount > 0
            conn.commit()
        
        if deleted:
            logger.info(f"Deleted session: {session_id}")
        return deleted
    
    def update_session_title(self, session_id: str, title: str) -> bool:
        """
        Update a session's title.
        
        Args:
            session_id: Session identifier
            title: New title
            
        Returns:
            True if updated, False if not found
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE sessions
                SET title = ?, updated_at = ?
                WHERE session_id = ?
            """, (title, datetime.now().isoformat(), session_id))
            updated = cursor.rowcount > 0
            conn.commit()
        
        return updated
    
    def get_conversation_history(
        self, 
        session_id: str, 
        limit: int = 10
    ) -> List[Dict[str, str]]:
        """
        Get recent conversation history for context.
        
        Args:
            session_id: Session identifier
            limit: Maximum number of messages to return
            
        Returns:
            List of message dictionaries with role and content
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT role, content
                FROM messages
                WHERE session_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
            """, (session_id, limit))
            
            messages = []
            for row in reversed(cursor.fetchall()):
                messages.append({
                    'role': row[0],
                    'content': row[1]
                })
            
            return messages
    
    @staticmethod
    def _generate_session_id() -> str:
        """Generate a unique session ID."""
        import uuid
        return f"session_{uuid.uuid4().hex[:16]}"
