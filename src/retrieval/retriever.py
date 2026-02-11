"""
Semantic retrieval module with hybrid search capabilities.
Combines dense vector search with optional keyword-based filtering.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
import re
from collections import Counter

from src.preprocessing import TextChunk
from src.retrieval.vector_store import VectorStore
from src.embeddings import EmbeddingGenerator
from config import settings

logger = logging.getLogger(__name__)


class SemanticRetriever:
    """
    Semantic retriever with hybrid search capabilities.
    Combines dense embeddings with keyword matching for better results.
    """
    
    def __init__(
        self, 
        vector_store: VectorStore,
        embedding_generator: EmbeddingGenerator,
        top_k: int = None,
        similarity_threshold: float = None,
        enable_reranking: bool = True
    ):
        """
        Initialize the semantic retriever.
        
        Args:
            vector_store: Vector store instance
            embedding_generator: Embedding generator instance
            top_k: Number of results to retrieve
            similarity_threshold: Minimum similarity score
            enable_reranking: Whether to enable result reranking
        """
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.top_k = top_k or settings.top_k_results
        self.similarity_threshold = similarity_threshold or settings.similarity_threshold
        self.enable_reranking = enable_reranking
    
    def retrieve(
        self, 
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        language: Optional[str] = None
    ) -> List[Tuple[TextChunk, float]]:
        """
        Retrieve relevant chunks for a query.
        
        Args:
            query: Search query
            top_k: Number of results (overrides default)
            filters: Metadata filters
            language: Query language ('en', 'ar', or None for auto-detect)
            
        Returns:
            List of (chunk, score) tuples sorted by relevance
        """
        k = top_k or self.top_k
        
        # Generate query embedding
        query_embedding = self.embedding_generator.encode_queries(query)
        
        # Perform vector search
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=k * 2 if self.enable_reranking else k,  # Get more for reranking
            filter_dict=filters
        )
        
        # Log retrieval results for debugging
        logger.info(f"Vector search returned {len(results)} results before filtering")
        if results:
            logger.info(f"Top score: {results[0][1]:.4f}, Threshold: {self.similarity_threshold:.4f}")
        
        # Filter by similarity threshold
        results = [
            (chunk, score) 
            for chunk, score in results 
            if score >= self.similarity_threshold
        ]
        
        logger.info(f"After threshold filtering: {len(results)} results remaining")
        
        # Rerank if enabled
        if self.enable_reranking and len(results) > 0:
            results = self._rerank_results(query, results, language)
        
        # Return top_k results
        return results[:k]
    
    def _rerank_results(
        self, 
        query: str, 
        results: List[Tuple[TextChunk, float]],
        language: Optional[str] = None
    ) -> List[Tuple[TextChunk, float]]:
        """
        Rerank results using additional signals.
        
        Args:
            query: Original query
            results: Initial results from vector search
            language: Query language
            
        Returns:
            Reranked results
        """
        # Extract query keywords
        query_keywords = self._extract_keywords(query, language)
        
        # Calculate new scores
        reranked_results = []
        
        for chunk, vector_score in results:
            # Calculate keyword overlap score
            chunk_keywords = self._extract_keywords(chunk.text, language)
            keyword_score = self._calculate_keyword_overlap(query_keywords, chunk_keywords)
            
            # Combine scores (weighted average)
            combined_score = 0.8 * vector_score + 0.2 * keyword_score
            
            reranked_results.append((chunk, combined_score))
        
        # Sort by combined score
        reranked_results.sort(key=lambda x: x[1], reverse=True)
        
        return reranked_results
    
    @staticmethod
    def _extract_keywords(text: str, language: Optional[str] = None) -> List[str]:
        """
        Extract keywords from text.
        
        Args:
            text: Input text
            language: Language code
            
        Returns:
            List of keywords
        """
        # Simple keyword extraction (can be improved with NLP)
        # Remove punctuation and convert to lowercase
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        
        # Split into words
        words = text.split()
        
        # Remove very short words (less than 3 characters)
        words = [w for w in words if len(w) >= 3]
        
        # Remove common stop words (simplified list)
        stop_words = {
            'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'her',
            'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how',
            # Arabic stop words
            'في', 'من', 'إلى', 'على', 'هذا', 'هذه', 'ذلك', 'التي', 'الذي', 'أن'
        }
        
        keywords = [w for w in words if w not in stop_words]
        
        return keywords
    
    @staticmethod
    def _calculate_keyword_overlap(keywords1: List[str], keywords2: List[str]) -> float:
        """
        Calculate keyword overlap between two lists.
        
        Args:
            keywords1: First keyword list
            keywords2: Second keyword list
            
        Returns:
            Overlap score (0-1)
        """
        if not keywords1 or not keywords2:
            return 0.0
        
        set1 = set(keywords1)
        set2 = set(keywords2)
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        if union == 0:
            return 0.0
        
        # Jaccard similarity
        return intersection / union


class HybridRetriever(SemanticRetriever):
    """
    Advanced retriever with hybrid search (dense + sparse).
    Combines semantic similarity with BM25-style keyword matching.
    """
    
    def __init__(self, *args, alpha: float = 0.7, **kwargs):
        """
        Initialize hybrid retriever.
        
        Args:
            *args: Arguments for SemanticRetriever
            alpha: Weight for semantic score (1-alpha for keyword score)
            **kwargs: Keyword arguments for SemanticRetriever
        """
        super().__init__(*args, **kwargs)
        self.alpha = alpha  # Weight for semantic vs keyword scores
    
    def retrieve(
        self, 
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        language: Optional[str] = None
    ) -> List[Tuple[TextChunk, float]]:
        """
        Retrieve using hybrid search.
        
        Args:
            query: Search query
            top_k: Number of results
            filters: Metadata filters
            language: Query language
            
        Returns:
            List of (chunk, score) tuples
        """
        k = top_k or self.top_k
        
        # Get semantic results
        semantic_results = super().retrieve(
            query=query,
            top_k=k * 3,  # Get more candidates
            filters=filters,
            language=language
        )
        
        # Calculate keyword-based scores
        query_keywords = self._extract_keywords(query, language)
        
        hybrid_results = []
        for chunk, semantic_score in semantic_results:
            # Calculate keyword score (BM25-inspired)
            chunk_keywords = self._extract_keywords(chunk.text, language)
            keyword_score = self._calculate_bm25_score(query_keywords, chunk_keywords)
            
            # Combine scores
            hybrid_score = self.alpha * semantic_score + (1 - self.alpha) * keyword_score
            
            hybrid_results.append((chunk, hybrid_score))
        
        # Sort by hybrid score
        hybrid_results.sort(key=lambda x: x[1], reverse=True)
        
        return hybrid_results[:k]
    
    @staticmethod
    def _calculate_bm25_score(
        query_keywords: List[str], 
        document_keywords: List[str],
        k1: float = 1.5,
        b: float = 0.75
    ) -> float:
        """
        Calculate BM25-inspired score.
        
        Args:
            query_keywords: Query keywords
            document_keywords: Document keywords
            k1: BM25 parameter
            b: BM25 parameter
            
        Returns:
            BM25-style score (normalized to 0-1)
        """
        if not query_keywords or not document_keywords:
            return 0.0
        
        # Count term frequencies
        doc_tf = Counter(document_keywords)
        doc_length = len(document_keywords)
        avg_doc_length = 100  # Simplified assumption
        
        score = 0.0
        for term in query_keywords:
            if term in doc_tf:
                tf = doc_tf[term]
                # Simplified BM25 formula
                idf = 1.0  # Simplified (would need collection stats)
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * (doc_length / avg_doc_length))
                score += idf * (numerator / denominator)
        
        # Normalize score to 0-1 range
        max_possible_score = len(query_keywords)
        if max_possible_score > 0:
            score = min(1.0, score / max_possible_score)
        
        return score


class MultiQueryRetriever(SemanticRetriever):
    """
    Retriever that generates multiple query variations for better recall.
    Useful for multilingual scenarios.
    """
    
    def retrieve(
        self, 
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        language: Optional[str] = None
    ) -> List[Tuple[TextChunk, float]]:
        """
        Retrieve using multiple query variations.
        
        Args:
            query: Original query
            top_k: Number of results
            filters: Metadata filters
            language: Query language
            
        Returns:
            List of (chunk, score) tuples
        """
        k = top_k or self.top_k
        
        # Generate query variations
        query_variations = self._generate_query_variations(query, language)
        
        # Retrieve for each variation
        all_results: Dict[str, Tuple[TextChunk, float]] = {}
        
        for variation in query_variations:
            results = super().retrieve(
                query=variation,
                top_k=k * 2,
                filters=filters,
                language=language
            )
            
            # Merge results, keeping the best score for each chunk
            for chunk, score in results:
                if chunk.chunk_id not in all_results or score > all_results[chunk.chunk_id][1]:
                    all_results[chunk.chunk_id] = (chunk, score)
        
        # Sort by score
        merged_results = sorted(
            all_results.values(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return merged_results[:k]
    
    @staticmethod
    def _generate_query_variations(query: str, language: Optional[str] = None) -> List[str]:
        """
        Generate query variations (simple version).
        In production, consider using an LLM for better variations.
        
        Args:
            query: Original query
            language: Query language
            
        Returns:
            List of query variations
        """
        variations = [query]
        
        # Add query without question words
        question_words = ['what', 'how', 'why', 'when', 'where', 'who', 'ما', 'كيف', 'لماذا', 'متى', 'أين', 'من']
        words = query.split()
        filtered_words = [w for w in words if w.lower() not in question_words]
        if len(filtered_words) > 0 and len(filtered_words) < len(words):
            variations.append(' '.join(filtered_words))
        
        return variations
