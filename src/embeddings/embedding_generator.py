"""
Embedding generation module using multilingual models.
Supports mmE5 and other multilingual embedding models.
"""
import logging
from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer

from config import settings

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generates embeddings for multilingual text using state-of-the-art models.
    Primary model: intfloat/multilingual-e5-large (supports 100+ languages including Arabic)
    """
    
    def __init__(
        self, 
        model_name: str = None,
        device: str = None,
        batch_size: int = 32
    ):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: Name of the sentence transformer model
            device: Device to run on ('cpu', 'cuda', 'mps')
            batch_size: Batch size for encoding
        """
        self.model_name = model_name or settings.embedding_model
        self.device = device or settings.embedding_device
        self.batch_size = batch_size
        
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        logger.info(f"Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def encode(
        self, 
        texts: Union[str, List[str]], 
        normalize: bool = True,
        show_progress: bool = False,
        prefix: str = None
    ) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Args:
            texts: Single text or list of texts to embed
            normalize: Whether to normalize embeddings to unit length
            show_progress: Show progress bar for batch encoding
            prefix: Optional prefix for query/passage distinction
                   For E5 models: use "query: " for queries, "passage: " for documents
            
        Returns:
            Numpy array of embeddings
        """
        # Convert single text to list
        if isinstance(texts, str):
            texts = [texts]
        
        # Add prefix if specified (important for E5 models)
        if prefix:
            texts = [f"{prefix}{text}" for text in texts]
        
        # Generate embeddings
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def encode_queries(self, queries: Union[str, List[str]], **kwargs) -> np.ndarray:
        """
        Encode queries with appropriate prefix for retrieval.
        
        Args:
            queries: Query text(s)
            **kwargs: Additional arguments for encode()
            
        Returns:
            Numpy array of query embeddings
        """
        # E5 models benefit from query prefix
        prefix = "query: " if "e5" in self.model_name.lower() else None
        return self.encode(queries, prefix=prefix, **kwargs)
    
    def encode_documents(self, documents: Union[str, List[str]], **kwargs) -> np.ndarray:
        """
        Encode documents with appropriate prefix for indexing.
        
        Args:
            documents: Document text(s)
            **kwargs: Additional arguments for encode()
            
        Returns:
            Numpy array of document embeddings
        """
        # E5 models benefit from passage prefix
        prefix = "passage: " if "e5" in self.model_name.lower() else None
        return self.encode(documents, prefix=prefix, **kwargs)
    
    def get_similarity(
        self, 
        embedding1: np.ndarray, 
        embedding2: np.ndarray
    ) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score
        """
        # Ensure embeddings are 1D
        if embedding1.ndim > 1:
            embedding1 = embedding1.flatten()
        if embedding2.ndim > 1:
            embedding2 = embedding2.flatten()
        
        # Calculate cosine similarity
        similarity = np.dot(embedding1, embedding2) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        )
        
        return float(similarity)
    
    def get_batch_similarities(
        self, 
        query_embedding: np.ndarray, 
        document_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Calculate similarities between a query and multiple documents.
        
        Args:
            query_embedding: Single query embedding (1D or 2D with shape (1, dim))
            document_embeddings: Multiple document embeddings (2D array)
            
        Returns:
            Array of similarity scores
        """
        # Ensure correct shapes
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Calculate cosine similarities
        similarities = np.dot(document_embeddings, query_embedding.T).flatten()
        
        return similarities


class MultilingualEmbedder:
    """
    Wrapper class with convenience methods for multilingual embedding.
    Optimized for English and Arabic content.
    """
    
    def __init__(self):
        """Initialize the multilingual embedder."""
        self.generator = EmbeddingGenerator()
    
    def embed_arabic_text(self, text: str) -> np.ndarray:
        """
        Embed Arabic text with appropriate preprocessing.
        
        Args:
            text: Arabic text
            
        Returns:
            Embedding vector
        """
        return self.generator.encode_documents(text)
    
    def embed_english_text(self, text: str) -> np.ndarray:
        """
        Embed English text.
        
        Args:
            text: English text
            
        Returns:
            Embedding vector
        """
        return self.generator.encode_documents(text)
    
    def embed_mixed_text(self, text: str) -> np.ndarray:
        """
        Embed text that contains both Arabic and English.
        
        Args:
            text: Mixed language text
            
        Returns:
            Embedding vector
        """
        # The multilingual model handles mixed content naturally
        return self.generator.encode_documents(text)
    
    def embed_batch(
        self, 
        texts: List[str], 
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Embed a batch of texts (any language).
        
        Args:
            texts: List of texts
            show_progress: Whether to show progress bar
            
        Returns:
            Array of embeddings
        """
        return self.generator.encode_documents(
            texts, 
            show_progress=show_progress
        )
