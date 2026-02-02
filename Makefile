# Makefile for Multilingual RAG System

.PHONY: help install setup test clean run examples interactive docs

# Default target
help:
	@echo "Multilingual RAG System - Available Commands"
	@echo "============================================="
	@echo ""
	@echo "Setup & Installation:"
	@echo "  make install        Install all dependencies"
	@echo "  make setup          Complete setup (install + config)"
	@echo ""
	@echo "Running:"
	@echo "  make run            Run quick start demo"
	@echo "  make examples       Run all examples"
	@echo "  make interactive    Start interactive mode"
	@echo ""
	@echo "Testing:"
	@echo "  make test           Run unit tests"
	@echo "  make test-verbose   Run tests with verbose output"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean          Clean generated files"
	@echo "  make clean-all      Clean everything including vector store"
	@echo ""
	@echo "Documentation:"
	@echo "  make docs           Open documentation"
	@echo "  make notebook       Start Jupyter notebook"
	@echo ""
	@echo "Utility:"
	@echo "  make stats          Show system statistics"
	@echo "  make lint           Run code linting"
	@echo "  make format         Format code with black"

# Installation
install:
	@echo "📦 Installing dependencies..."
	pip install --upgrade pip
	pip install -r requirements.txt
	@echo "✅ Installation complete!"

setup: install
	@echo "⚙️  Setting up configuration..."
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo "📝 Created .env file - Please add your GEMINI_API_KEY"; \
	else \
		echo "ℹ️  .env file already exists"; \
	fi
	@echo "✅ Setup complete!"
	@echo ""
	@echo "⚠️  IMPORTANT: Edit .env and add your GEMINI_API_KEY"
	@echo "   Get one at: https://makersuite.google.com/app/apikey"

# Running
run:
	@echo "🚀 Running quick start..."
	python quickstart.py

examples:
	@echo "📚 Running all examples..."
	python examples.py

interactive:
	@echo "💬 Starting interactive mode..."
	python cli.py interactive

# Testing
test:
	@echo "🧪 Running tests..."
	pytest tests/ -v

test-verbose:
	@echo "🧪 Running tests (verbose)..."
	pytest tests/ -vv -s

# Cleaning
clean:
	@echo "🧹 Cleaning generated files..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache 2>/dev/null || true
	rm -rf logs/*.log 2>/dev/null || true
	@echo "✅ Cleanup complete!"

clean-all: clean
	@echo "🧹 Cleaning everything including vector store..."
	rm -rf data/vector_store 2>/dev/null || true
	rm -rf data/sample_documents 2>/dev/null || true
	@echo "✅ Full cleanup complete!"

# Documentation
docs:
	@echo "📖 Opening documentation..."
	@if command -v open > /dev/null; then \
		open README.md; \
	else \
		cat README.md; \
	fi

notebook:
	@echo "📓 Starting Jupyter notebook..."
	jupyter notebook tutorial.ipynb

# Utility commands
stats:
	@echo "📊 System statistics:"
	python cli.py stats

lint:
	@echo "🔍 Running linter..."
	@if command -v ruff > /dev/null; then \
		ruff check src/; \
	else \
		echo "⚠️  ruff not installed. Install with: pip install ruff"; \
	fi

format:
	@echo "✨ Formatting code..."
	@if command -v black > /dev/null; then \
		black src/ tests/ *.py; \
	else \
		echo "⚠️  black not installed. Install with: pip install black"; \
	fi

# Development helpers
dev-install: install
	@echo "📦 Installing development dependencies..."
	pip install pytest pytest-asyncio black ruff jupyter ipywidgets
	@echo "✅ Development setup complete!"

check: lint test
	@echo "✅ All checks passed!"

# Quick commands
q: run
e: examples
i: interactive
t: test
c: clean
