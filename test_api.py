"""Test script for the FastAPI backend."""

import requests
import time
from pathlib import Path

# API base URL
BASE_URL = "http://localhost:8000"


def test_health():
    """Test health endpoint."""
    print("\n🔍 Testing Health Endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {data['status']}")
        print(f"   📊 Documents: {data['document_count']}")
        print(f"   🤖 LLM: {data['llm_model']}")
        return True
    else:
        print(f"   ❌ Error: {response.text}")
        return False


def test_upload():
    """Test document upload."""
    print("\n📤 Testing Document Upload...")
    
    # Use sample.pdf from test directory
    test_file = Path("test/sample.pdf")
    
    if not test_file.exists():
        print("   ⚠️ Sample file not found, skipping upload test")
        return False
    
    with open(test_file, "rb") as f:
        files = {"file": (test_file.name, f, "application/pdf")}
        response = requests.post(
            f"{BASE_URL}/documents/upload",
            files=files,
            params={"chunking_strategy": "structural"}
        )
    
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Success: {data['message']}")
        print(f"   📄 Chunks: {data['chunks_created']}")
        print(f"   ⏱️ Time: {data['processing_time']:.2f}s")
        return True
    else:
        print(f"   ❌ Error: {response.text}")
        return False


def test_query():
    """Test query endpoint."""
    print("\n💬 Testing Query Endpoint...")
    
    payload = {
        "question": "What is artificial intelligence?",
        "language": "auto",
        "top_k": 3
    }
    
    response = requests.post(f"{BASE_URL}/query", json=payload)
    print(f"   Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Answer received ({len(data['answer'])} chars)")
        print(f"   📚 Citations: {len(data['citations'])}")
        print(f"   ⏱️ Time: {data['processing_time']:.2f}s")
        print(f"\n   Answer preview: {data['answer'][:200]}...")
        return True
    else:
        print(f"   ❌ Error: {response.text}")
        return False


def test_list_documents():
    """Test list documents endpoint."""
    print("\n📋 Testing List Documents...")
    
    response = requests.get(f"{BASE_URL}/documents")
    print(f"   Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Found {data['total_count']} documents")
        for doc in data['documents'][:3]:  # Show first 3
            print(f"      • {doc['filename']} ({doc['chunk_count']} chunks)")
        return True
    else:
        print(f"   ❌ Error: {response.text}")
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("🧪 Testing FastAPI Backend")
    print("=" * 60)
    
    # Check if server is running
    try:
        requests.get(f"{BASE_URL}/", timeout=2)
    except requests.exceptions.ConnectionError:
        print("\n❌ Backend server is not running!")
        print("   Start it with: python run_backend.py")
        return
    
    # Run tests
    results = {
        "Health Check": test_health(),
        "Document Upload": test_upload(),
        "Query": test_query(),
        "List Documents": test_list_documents(),
    }
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 Test Summary")
    print("=" * 60)
    
    passed = sum(results.values())
    total = len(results)
    
    for test, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {status} - {test}")
    
    print(f"\n   Total: {passed}/{total} tests passed")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
