#!/usr/bin/env python3
"""Run the Gradio frontend interface."""

from src.frontend.gradio_app import launch

if __name__ == "__main__":
    print("🚀 Starting Gradio Frontend...")
    print("🌐 Interface will open at: http://localhost:7860")
    print("\n Press Ctrl+C to stop\n")
    
    launch(
        share=False,  # Set to True to create a public share link
        server_port=7860,
    )
