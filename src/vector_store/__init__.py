"""
Vector store module for RAG Chat system.
Handles storage and retrieval using ChromaDB.
"""

from .chroma_store import ChromaVectorStore, create_vector_store

__all__ = [
    'ChromaVectorStore',
    'create_vector_store'
]