"""
Unit tests for the preprocessing module.
"""
import pytest
from src.preprocessing import TextNormalizer, TextChunker, ArabicNormalizer, TextChunk


class TestArabicNormalizer:
    """Tests for Arabic text normalization."""
    
    def test_remove_diacritics(self):
        """Test diacritic removal."""
        text = "مَرْحَبًا"
        normalized = ArabicNormalizer.normalize(text, remove_diacritics=True)
        assert "َ" not in normalized
        assert "ْ" not in normalized
        assert "ً" not in normalized
    
    def test_normalize_alef(self):
        """Test Alef normalization."""
        text = "أإآ"
        normalized = ArabicNormalizer.normalize(text)
        assert normalized == "ااا"
    
    def test_normalize_yeh(self):
        """Test Yeh normalization."""
        text = "على"
        normalized = ArabicNormalizer.normalize(text)
        assert "ي" in normalized


class TestTextNormalizer:
    """Tests for general text normalizer."""
    
    def test_normalize_english(self):
        """Test English text normalization."""
        normalizer = TextNormalizer()
        text = "  Hello   World  "
        normalized = normalizer.normalize(text, language="en")
        assert normalized == "Hello World"
    
    def test_normalize_arabic(self):
        """Test Arabic text normalization."""
        normalizer = TextNormalizer()
        text = "  مرحبا   بك  "
        normalized = normalizer.normalize(text, language="ar")
        assert normalized.strip() == "مرحبا بك"
    
    def test_detect_language(self):
        """Test language detection."""
        normalizer = TextNormalizer()
        assert normalizer._detect_language("Hello World") == "en"
        assert normalizer._detect_language("مرحبا بالعالم") == "ar"


class TestTextChunker:
    """Tests for text chunking."""
    
    def test_chunk_by_size(self):
        """Test basic chunking."""
        chunker = TextChunker(chunk_size=50, chunk_overlap=10, respect_sentence_boundaries=False)
        text = "a" * 200
        chunks = chunker.chunk_text(text, "doc1")
        
        assert len(chunks) > 1
        assert all(len(chunk.text) <= 50 for chunk in chunks)
    
    def test_chunk_by_sentences(self):
        """Test sentence-aware chunking."""
        chunker = TextChunker(chunk_size=100, chunk_overlap=10, respect_sentence_boundaries=True)
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        chunks = chunker.chunk_text(text, "doc1")
        
        assert len(chunks) >= 1
        # Check that chunks contain complete sentences
        assert all(chunk.text.strip() for chunk in chunks)
    
    def test_chunk_metadata(self):
        """Test chunk metadata."""
        chunker = TextChunker()
        text = "Test text for chunking."
        metadata = {"source": "test.txt"}
        chunks = chunker.chunk_text(text, "doc1", metadata)
        
        assert len(chunks) > 0
        assert chunks[0].doc_id == "doc1"
        assert chunks[0].metadata["source"] == "test.txt"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
