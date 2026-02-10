#!/usr/bin/env python3
"""Run both backend and frontend servers simultaneously."""

import subprocess
import sys
import time
import signal
import os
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
        backend_cmd = [sys.executable, str(PROJECT_ROOT / "run_backend.py")]
        backend_process = subprocess.Popen(
            backend_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=os.environ.copy()
        )
        processes.append(("Backend", backend_process))
        
        # Wait for backend to start
        print("   Waiting for backend to initialize...")
        time.sleep(5)
        
        # Check if backend is still running
        if backend_process.poll() is not None:
            output, _ = backend_process.communicate()
            print(f"\n❌ Backend failed to start:")
            print(output)
            return
        
        print("   ✅ Backend started")
        
        # Start frontend
        print("\n2️⃣ Starting Gradio Frontend (port 7860)...")
        frontend_cmd = [sys.executable, str(PROJECT_ROOT / "run_frontend.py")]
        frontend_process = subprocess.Popen(
            frontend_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=os.environ.copy()
        )
        processes.append(("Frontend", frontend_process))
        
        # Wait for frontend to start
        print("   Waiting for frontend to initialize...")
        time.sleep(5)
        
        # Check if frontend is still running
        if frontend_process.poll() is not None:
            output, _ = frontend_process.communicate()
            print(f"\n❌ Frontend failed to start:")
            print(output)
            return
        
        print("   ✅ Frontend started")
        
        print("\n" + "=" * 60)
        print("✅ Both servers started successfully!")
        print("\n📍 Access Points:")
        print("   • Gradio UI:  http://localhost:7860")
        print("   • API Docs:   http://localhost:8000/docs")
        print("   • API Health: http://localhost:8000/health")
        print("\n⚠️  Press Ctrl+C to stop all servers")
        print("=" * 60 + "\n")
        
        # Monitor processes
        while True:
            for name, process in processes:
                retcode = process.poll()
                if retcode is not None:
                    # Process exited
                    output, _ = process.communicate()
                    print(f"\n⚠️ {name} process exited with code {retcode}")
                    if output:
                        print(f"Last output:\n{output[-500:]}")  # Last 500 chars
                    return
            time.sleep(2)
            
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping servers...")
    finally:
        # Clean up processes
        for name, process in processes:
            if process.poll() is None:  # Still running
                print(f"   Stopping {name}...")
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    print(f"   Force killing {name}...")
                    process.kill()
        print("✅ All servers stopped\n")

if __name__ == "__main__":
    run_servers()
