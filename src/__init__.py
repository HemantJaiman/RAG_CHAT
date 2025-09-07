"""
RAG Chat System - Main Module
A comprehensive Retrieval-Augmented Generation system for document Q&A.
"""

from .config import config
from .document_processing import DocumentProcessor, TextChunker
from .embeddings import EmbeddingGenerator
from .vector_store import ChromaVectorStore
from .retriever import DocumentRetriever
from .llm import LLMGenerator, PromptTemplates
from .chat import ConversationMemory, SessionManager

__version__ = "1.0.0"
__author__ = "RAG Chat Team"

__all__ = [
    'config',
    'DocumentProcessor',
    'TextChunker', 
    'EmbeddingGenerator',
    'ChromaVectorStore',
    'DocumentRetriever',
    'LLMGenerator',
    'PromptTemplates',
    'ConversationMemory',
    'SessionManager'
]