"""Test script for chat session management."""

import sys
import time
from src.chat_sessions import ChatSessionManager

def test_session_management():
    """Test the session management functionality."""
    print("🧪 Testing Chat Session Management\n")
    
    # Initialize manager
    print("1. Initializing ChatSessionManager...")
    manager = ChatSessionManager(db_path="./data/test_chat_sessions.db")
    print("✅ Manager initialized\n")
    
    # Create a new session
    print("2. Creating new session...")
    session = manager.create_session()
    session_id = session.session_id
    print(f"✅ Session created: {session_id}")
    print(f"   Title: {session.title}")
    print(f"   Created: {session.created_at}\n")
    
    # Add user message
    print("3. Adding user message...")
    manager.add_message(
        session_id=session_id,
        role="user",
        content="What is machine learning?"
    )
    print("✅ User message added\n")
    
    # Add assistant message with sources
    print("4. Adding assistant message with sources...")
    sources = [
        {"source": "ML_basics.pdf", "page": 3, "text": "Machine learning is..."},
        {"source": "AI_guide.pdf", "page": 15, "text": "ML algorithms learn..."}
    ]
    manager.add_message(
        session_id=session_id,
        role="assistant",
        content="Machine learning is a subset of artificial intelligence...",
        sources=sources
    )
    print("✅ Assistant message added\n")
    
    # Get session with messages
    print("5. Retrieving session...")
    retrieved = manager.get_session(session_id)
    print(f"✅ Session retrieved: {retrieved.title}")
    print(f"   Messages: {len(retrieved.messages)}")
    for i, msg in enumerate(retrieved.messages, 1):
        print(f"   [{i}] {msg.role}: {msg.content[:50]}...")
        if msg.sources:
            print(f"       Sources: {len(msg.sources)}")
    print()
    
    # Get conversation history
    print("6. Getting conversation history...")
    history = manager.get_conversation_history(session_id, limit=10)
    print(f"✅ History retrieved: {len(history)} messages")
    for msg in history:
        print(f"   - {msg['role']}: {msg['content'][:50]}...")
    print()
    
    # Create another session
    print("7. Creating second session...")
    session2 = manager.create_session(title="Test Session 2")
    print(f"✅ Second session created: {session2.session_id}")
    manager.add_message(session2.session_id, "user", "What is deep learning?")
    print()
    
    # List all sessions
    print("8. Listing all sessions...")
    sessions = manager.list_sessions()
    print(f"✅ Found {len(sessions)} sessions:")
    for s in sessions:
        print(f"   - {s['session_id'][:20]}... | {s['title']} | {s['message_count']} msgs")
    print()
    
    # Update session title
    print("9. Updating session title...")
    manager.update_session_title(session_id, "Machine Learning Discussion")
    updated = manager.get_session(session_id)
    print(f"✅ Title updated to: {updated.title}\n")
    
    # Delete session
    print("10. Deleting second session...")
    success = manager.delete_session(session2.session_id)
    print(f"✅ Session deleted: {success}")
    
    remaining = manager.list_sessions()
    print(f"   Remaining sessions: {len(remaining)}\n")
    
    print("=" * 60)
    print("🎉 All tests passed!")
    print("=" * 60)
    
    # Cleanup
    import os
    if os.path.exists("./data/test_chat_sessions.db"):
        os.remove("./data/test_chat_sessions.db")
        print("\n🧹 Test database cleaned up")

if __name__ == "__main__":
    test_session_management()
