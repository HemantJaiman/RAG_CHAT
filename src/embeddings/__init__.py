"""
Embeddings module for RAG Chat system.
Handles generation of text embeddings using sentence-transformers.
"""

from .generator import EmbeddingGenerator, create_embedding_generator

__all__ = [
    'EmbeddingGenerator',
    'create_embedding_generator'
]