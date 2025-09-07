# RAG Chat Configuration
import os
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class DocumentConfig:
    """Configuration for document processing"""
    chunk_size: int = 500
    chunk_overlap: int = 50
    supported_extensions: List[str] = None
    
    def __post_init__(self):
        if self.supported_extensions is None:
            self.supported_extensions = ['.pdf', '.docx', '.xlsx', '.txt', '.pptx']

@dataclass
class EmbeddingConfig:
    """Configuration for embeddings"""
    model_name: str = "all-MiniLM-L6-v2"
    device: str = "cpu"  # or "cuda" if GPU available
    
@dataclass
class VectorStoreConfig:
    """Configuration for vector store"""
    persist_directory: str = "./data/chroma_db"
    collection_name: str = "documents"
    
@dataclass
class LLMConfig:
    """Configuration for LLM"""
    model_name: str = "microsoft/DialoGPT-medium"  # Start with smaller model
    max_tokens: int = 512
    temperature: float = 0.7
    device: str = "cpu"
    
@dataclass
class ChatConfig:
    """Configuration for chat functionality"""
    max_history_length: int = 10
    context_window_size: int = 4000

@dataclass
class AppConfig:
    """Main application configuration"""
    upload_dir: str = "./uploads"
    max_file_size_mb: int = 50
    
    # Component configs
    document: DocumentConfig = None
    embedding: EmbeddingConfig = None
    vector_store: VectorStoreConfig = None
    llm: LLMConfig = None
    chat: ChatConfig = None
    
    def __post_init__(self):
        if self.document is None:
            self.document = DocumentConfig()
        if self.embedding is None:
            self.embedding = EmbeddingConfig()
        if self.vector_store is None:
            self.vector_store = VectorStoreConfig()
        if self.llm is None:
            self.llm = LLMConfig()
        if self.chat is None:
            self.chat = ChatConfig()
            
        # Create directories if they don't exist
        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.vector_store.persist_directory, exist_ok=True)

# Global config instance
config = AppConfig()