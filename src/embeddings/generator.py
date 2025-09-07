"""
Text embedding generation using sentence-transformers.
Provides efficient encoding of text into vector representations.
"""

import logging
import numpy as np
from typing import List, Union, Optional
import torch

from sentence_transformers import SentenceTransformer
from ..config import config

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """Generates embeddings for text using sentence-transformers models."""
    
    def __init__(self, 
                 model_name: str = None,
                 device: str = None,
                 normalize_embeddings: bool = True):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: Name of the sentence-transformer model
            device: Device to run the model on ('cpu' or 'cuda')
            normalize_embeddings: Whether to normalize embeddings to unit length
        """
        self.model_name = model_name or config.embedding.model_name
        self.device = device or config.embedding.device
        self.normalize_embeddings = normalize_embeddings
        
        # Auto-detect CUDA availability
        if self.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, falling back to CPU")
            self.device = "cpu"
        
        logger.info(f"Loading embedding model: {self.model_name} on {self.device}")
        
        try:
            self.model = SentenceTransformer(self.model_name)
            self.model.to(self.device)
            
            # Get embedding dimension
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded successfully. Embedding dimension: {self.embedding_dim}")
            
        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {e}")
            raise RuntimeError(f"Could not initialize embedding model: {e}")
    
    def encode(self, 
               texts: Union[str, List[str]], 
               batch_size: int = 32,
               show_progress: bool = False) -> np.ndarray:
        """
        Generate embeddings for input texts.
        
        Args:
            texts: Single text string or list of texts
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        if not texts:
            return np.array([])
        
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize_embeddings
            )
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise RuntimeError(f"Failed to generate embeddings: {e}")
    
    def encode_single(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
            
        Returns:
            1D numpy array representing the embedding
        """
        embedding = self.encode([text])
        return embedding[0] if len(embedding) > 0 else np.array([])
    
    def encode_batch(self, 
                     texts: List[str], 
                     batch_size: int = 32) -> List[np.ndarray]:
        """
        Generate embeddings for a batch of texts.
        
        Args:
            texts: List of input texts
            batch_size: Batch size for processing
            
        Returns:
            List of embedding arrays
        """
        embeddings = self.encode(texts, batch_size=batch_size)
        return [embeddings[i] for i in range(len(embeddings))]
    
    def similarity(self, 
                   embedding1: np.ndarray, 
                   embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Cosine similarity score
        """
        # Ensure embeddings are normalized
        if not self.normalize_embeddings:
            embedding1 = embedding1 / np.linalg.norm(embedding1)
            embedding2 = embedding2 / np.linalg.norm(embedding2)
        
        return np.dot(embedding1, embedding2)
    
    def batch_similarity(self, 
                        query_embedding: np.ndarray, 
                        doc_embeddings: np.ndarray) -> np.ndarray:
        """
        Calculate similarities between a query and multiple document embeddings.
        
        Args:
            query_embedding: Query embedding (1D array)
            doc_embeddings: Document embeddings (2D array)
            
        Returns:
            Array of similarity scores
        """
        # Ensure proper shapes
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        if doc_embeddings.ndim == 1:
            doc_embeddings = doc_embeddings.reshape(1, -1)
        
        # Calculate cosine similarities
        similarities = np.dot(doc_embeddings, query_embedding.T).flatten()
        
        return similarities
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'embedding_dimension': self.embedding_dim,
            'normalize_embeddings': self.normalize_embeddings,
            'max_sequence_length': getattr(self.model, 'max_seq_length', 'Unknown')
        }
    
    def encode_chunks(self, chunks: List) -> List[np.ndarray]:
        """
        Encode a list of text chunks.
        
        Args:
            chunks: List of Chunk objects with 'text' attribute
            
        Returns:
            List of embeddings corresponding to each chunk
        """
        texts = [chunk.text for chunk in chunks]
        return self.encode_batch(texts)


def create_embedding_generator(model_name: str = None, 
                             device: str = None) -> EmbeddingGenerator:
    """
    Factory function to create an embedding generator.
    
    Args:
        model_name: Name of the sentence-transformer model
        device: Device to run on ('cpu' or 'cuda')
        
    Returns:
        EmbeddingGenerator instance
    """
    return EmbeddingGenerator(model_name=model_name, device=device)


# Popular embedding models for different use cases
EMBEDDING_MODELS = {
    'default': 'all-MiniLM-L6-v2',  # Fast and efficient
    'high_quality': 'all-mpnet-base-v2',  # Higher quality, slower
    'multilingual': 'paraphrase-multilingual-MiniLM-L12-v2',  # Multi-language
    'large': 'all-MiniLM-L12-v2',  # Larger model for better performance
    'fast': 'all-MiniLM-L6-v2',  # Fastest option
}