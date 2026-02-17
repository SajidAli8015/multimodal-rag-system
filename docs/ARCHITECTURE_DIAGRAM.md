# Chat Session Management - Architecture Diagram

## System Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                     USER INTERFACE (Gradio)                      │
│                                                                  │
│  ┌────────────────┐              ┌─────────────────────────┐   │
│  │  Left Sidebar  │              │   Main Chat Area        │   │
│  │                │              │                         │   │
│  │ ➕ New Chat    │              │  User: What is ML?      │   │
│  │ 🔄 Refresh     │              │  Bot: ML is...          │   │
│  │                │              │                         │   │
│  │ 📋 Sessions:   │              │  [Language] [Top-K]     │   │
│  │  • Session 1   │              │  [Ask Question...]      │   │
│  │  • Session 2   │              │                         │   │
│  │                │              └─────────────────────────┘   │
│  │ 📂 Load        │                                             │
│  │ 🗑️ Delete      │                                             │
│  └────────────────┘                                             │
└──────────────────────────┬──────────────────────────────────────┘
                           │ HTTP REST API
┌──────────────────────────▼──────────────────────────────────────┐
│                    BACKEND API (FastAPI)                         │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │          Session Endpoints                               │   │
│  │  POST   /sessions           - Create new session        │   │
│  │  GET    /sessions           - List all sessions         │   │
│  │  GET    /sessions/{id}      - Get session details       │   │
│  │  DELETE /sessions/{id}      - Delete session            │   │
│  │  PATCH  /sessions/{id}      - Update session title      │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │          Query Endpoints (With Session Context)          │   │
│  │  POST   /query              - Query with session_id     │   │
│  │  POST   /query/stream       - Stream with session_id    │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                  │
└──────────────────┬──────────────────────────────────────────────┘
                   │
    ┌──────────────┴──────────────┐
    │                             │
    ▼                             ▼
┌─────────────────┐    ┌──────────────────────┐
│  Session        │    │  RAG System          │
│  Manager        │    │  (MultilingualRAG)   │
│                 │    │                      │
│  • Get History  │    │  • Retrieve Chunks   │
│  • Add Message  │    │  • Generate Answer   │
│  • Save Session │    │  • Add Citations     │
└────────┬────────┘    └──────────┬───────────┘
         │                        │
         ▼                        ▼
┌──────────────────┐    ┌────────────────────┐
│  SQLite DB       │    │  ChromaDB Vector   │
│  chat_sessions   │    │  Store             │
│  .db             │    │                    │
└──────────────────┘    └────────────────────┘
```

## Conversation Flow with Context

```
Step 1: User Creates Session
┌───────────────────────────────────────┐
│ User clicks "New Chat"                │
│ Frontend → POST /sessions             │
│ Backend creates session_abc123        │
│ Returns: session_id                   │
│ Frontend stores current_session_id    │
└───────────────────────────────────────┘

Step 2: User Asks First Question
┌───────────────────────────────────────────────────┐
│ User: "What is machine learning?"                 │
│                                                   │
│ Frontend → POST /query/stream {                   │
│   question: "What is machine learning?",          │
│   session_id: "session_abc123"                    │
│ }                                                 │
│                                                   │
│ Backend:                                          │
│ 1. Get conversation history (empty - first msg)   │
│ 2. Retrieve relevant chunks from docs            │
│ 3. Build prompt with history + context           │
│ 4. Stream answer from Gemini                     │
│ 5. Save user message to DB                       │
│ 6. Save assistant answer to DB                   │
└───────────────────────────────────────────────────┘

Step 3: User Asks Follow-up Question
┌───────────────────────────────────────────────────┐
│ User: "Can you give me an example?"               │
│                                                   │
│ Frontend → POST /query/stream {                   │
│   question: "Can you give me an example?",        │
│   session_id: "session_abc123"                    │
│ }                                                 │
│                                                   │
│ Backend:                                          │
│ 1. Get conversation history:                     │
│    [                                              │
│      {role: "user", content: "What is ML?"},      │
│      {role: "assistant", content: "ML is..."}     │
│    ]                                              │
│ 2. Retrieve relevant chunks                      │
│ 3. Build prompt:                                 │
│    Previous Conversation:                         │
│    User: What is machine learning?                │
│    Assistant: Machine learning is...              │
│                                                   │
│    Context: [doc chunks...]                       │
│                                                   │
│    Question: Can you give me an example?          │
│ 4. Stream answer (with context awareness!)       │
│ 5. Save both messages to DB                      │
└───────────────────────────────────────────────────┘

Step 4: User Loads Previous Session
┌───────────────────────────────────────────────────┐
│ User selects session from dropdown                │
│ Frontend → GET /sessions/session_abc123           │
│                                                   │
│ Backend:                                          │
│ 1. Query DB for session                          │
│ 2. Join with messages table                      │
│ 3. Return full conversation                      │
│                                                   │
│ Frontend:                                         │
│ 1. Parse messages                                │
│ 2. Convert to Gradio chat format                 │
│ 3. Display full conversation history             │
│ 4. Set current_session_id                        │
│                                                   │
│ Result: User can continue from where they left   │
└───────────────────────────────────────────────────┘
```

## Database Schema

```
┌────────────────────────────────────┐
│          sessions                   │
├────────────────────────────────────┤
│ session_id    TEXT PRIMARY KEY     │
│ title         TEXT                 │
│ created_at    TEXT (ISO timestamp) │
│ updated_at    TEXT (ISO timestamp) │
│ metadata      TEXT (JSON)          │
└────────────────┬───────────────────┘
                 │ 1
                 │
                 │ N
┌────────────────▼───────────────────┐
│          messages                   │
├────────────────────────────────────┤
│ id            INTEGER PRIMARY KEY  │
│ session_id    TEXT (FK)            │
│ role          TEXT (user/assistant)│
│ content       TEXT                 │
│ timestamp     TEXT (ISO timestamp) │
│ sources       TEXT (JSON array)    │
└────────────────────────────────────┘

Index: idx_session_messages ON (session_id, timestamp)
```

## Message Flow Example

```
Session: session_abc123
Title: "Machine Learning Discussion"

Messages:
[1] 2026-02-18T00:04:20 | user | "What is machine learning?"
[2] 2026-02-18T00:04:25 | assistant | "Machine learning is..." + sources
[3] 2026-02-18T00:05:10 | user | "Can you give me an example?"
[4] 2026-02-18T00:05:15 | assistant | "Sure! Based on our..." + sources
[5] 2026-02-18T00:06:30 | user | "How does it differ from AI?"
[6] 2026-02-18T00:06:35 | assistant | "Unlike AI which we..." + sources

When user asks question [5]:
→ System retrieves messages [1-4] as conversation history
→ Adds to prompt for context-aware answer
→ Saves messages [5-6] to database
```

## Prompt Construction

```
┌───────────────────────────────────────────────────┐
│              SYSTEM PROMPT                         │
│  "You are a helpful AI assistant..."              │
└───────────────────────────────────────────────────┘
                        │
┌───────────────────────▼───────────────────────────┐
│         CONVERSATION HISTORY                       │
│  Previous Conversation:                           │
│  User: What is machine learning?                  │
│  Assistant: Machine learning is a subset of AI... │
│  User: Can you give me an example?                │
│  Assistant: Sure! A common example is...          │
└───────────────────────────────────────────────────┘
                        │
┌───────────────────────▼───────────────────────────┐
│              CONTEXT                               │
│  [Source 1] Machine learning algorithms...        │
│  [Source 2] Examples of ML include...             │
│  [Source 3] ML differs from traditional...        │
└───────────────────────────────────────────────────┘
                        │
┌───────────────────────▼───────────────────────────┐
│           CURRENT QUESTION                         │
│  Question: How does it differ from AI?            │
└───────────────────────────────────────────────────┘
                        │
┌───────────────────────▼───────────────────────────┐
│              ANSWER                                │
│  Answer: [Generated by Gemini with full context]  │
└───────────────────────────────────────────────────┘
```

## Key Benefits

1. **Conversation Continuity**
   - "It" and "that" references work correctly
   - LLM remembers what was discussed
   - Natural conversation flow

2. **Context Awareness**
   - Follow-up questions don't need full context
   - LLM can reference previous answers
   - Clarification requests work naturally

3. **Persistence**
   - Sessions survive restarts
   - No data loss
   - Can return to conversations days later

4. **Multi-Topic Management**
   - Separate sessions for different topics
   - Easy switching between conversations
   - Clean organization

5. **ChatGPT-like UX**
   - Familiar interface
   - Session sidebar
   - Easy session management
