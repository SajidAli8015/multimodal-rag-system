#!/usr/bin/env python3
"""Run both backend and frontend servers simultaneously."""

import subprocess
import sys
import time
import signal
from pathlib import Path

# Get the project root directory
PROJECT_ROOT = Path(__file__).parent

def run_servers():
    """Run both backend and frontend servers."""
    processes = []
    
    try:
        print("🚀 Starting Multilingual RAG System...")
        print("=" * 60)
        
        # Start backend
        print("\n1️⃣ Starting FastAPI Backend (port 8000)...")
        backend_process = subprocess.Popen(
            [sys.executable, str(PROJECT_ROOT / "run_backend.py")],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        processes.append(("Backend", backend_process))
        time.sleep(2)
        
        # Start frontend
        print("\n2️⃣ Starting Gradio Frontend (port 7860)...")
        frontend_process = subprocess.Popen(
            [sys.executable, str(PROJECT_ROOT / "run_frontend.py")],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        processes.append(("Frontend", frontend_process))
        
        print("\n" + "=" * 60)
        print("✅ Both servers started successfully!")
        print("\n📍 Access Points:")
        print("   • Gradio UI:  http://localhost:7860")
        print("   • API Docs:   http://localhost:8000/docs")
        print("   • API Health: http://localhost:8000/health")
        print("\n⚠️  Press Ctrl+C to stop all servers")
        print("=" * 60 + "\n")
        
        # Wait for processes
        while True:
            for name, process in processes:
                if process.poll() is not None:
                    print(f"\n⚠️ {name} process exited unexpectedly")
                    return
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping servers...")
    finally:
        # Clean up processes
        for name, process in processes:
            print(f"   Stopping {name}...")
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        print("✅ All servers stopped\n")

if __name__ == "__main__":
    run_servers()
