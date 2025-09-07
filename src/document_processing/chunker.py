"""
Text chunking utilities for splitting documents into manageable pieces.
Implements various chunking strategies for optimal RAG performance.
"""

import re
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    
from ..config import config

logger = logging.getLogger(__name__)

@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    text: str
    chunk_id: str
    source_file: str
    page_number: Optional[int] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    token_count: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None

class TextChunker:
    """Handles splitting text into chunks for RAG processing."""
    
    def __init__(self, 
                 chunk_size: int = None,
                 chunk_overlap: int = None,
                 encoding_name: str = "cl100k_base"):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Maximum size of each chunk in tokens
            chunk_overlap: Number of tokens to overlap between chunks
            encoding_name: Tokenizer encoding to use for token counting
        """
        self.chunk_size = chunk_size or config.document.chunk_size
        self.chunk_overlap = chunk_overlap or config.document.chunk_overlap
        self.encoding_name = encoding_name
        
        # Initialize tokenizer if available
        if TIKTOKEN_AVAILABLE:
            try:
                self.encoding = tiktoken.get_encoding(encoding_name)
            except Exception as e:
                logger.warning(f"Failed to load tokenizer {encoding_name}: {e}")
                self.encoding = None
        else:
            logger.warning("tiktoken not available, using character-based chunking")
            self.encoding = None
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.encoding:
            return len(self.encoding.encode(text))
        else:
            # Fallback: estimate tokens as words * 1.3
            return int(len(text.split()) * 1.3)
    
    def chunk_text(self, 
                   text: str, 
                   source_file: str,
                   metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        Split text into chunks using the configured strategy.
        
        Args:
            text: Text to chunk
            source_file: Source file name for metadata
            metadata: Additional metadata to include
            
        Returns:
            List of text chunks
        """
        if not text.strip():
            return []
        
        # Choose chunking strategy based on text length
        token_count = self.count_tokens(text)
        
        if token_count <= self.chunk_size:
            # Text is small enough, return as single chunk
            return [self._create_chunk(
                text=text,
                chunk_id=f"{source_file}_chunk_0",
                source_file=source_file,
                start_char=0,
                end_char=len(text),
                metadata=metadata
            )]
        
        # Use recursive text splitting for longer texts
        return self._recursive_text_splitting(text, source_file, metadata)
    
    def chunk_document(self, 
                      document_result: Dict[str, Any]) -> List[Chunk]:
        """
        Chunk a document processing result.
        
        Args:
            document_result: Result from DocumentProcessor.extract_text()
            
        Returns:
            List of text chunks
        """
        chunks = []
        text = document_result['text']
        metadata = document_result['metadata']
        source_file = metadata['filename']
        
        # If document has pages, process them separately
        if 'pages' in document_result and document_result['pages']:
            for page_num, page_text in enumerate(document_result['pages']):
                if page_text.strip():
                    page_metadata = {**metadata, 'page_number': page_num + 1}
                    page_chunks = self.chunk_text(
                        text=page_text,
                        source_file=source_file,
                        metadata=page_metadata
                    )
                    
                    # Update chunk IDs to include page number
                    for i, chunk in enumerate(page_chunks):
                        chunk.chunk_id = f"{source_file}_page_{page_num + 1}_chunk_{i}"
                        chunk.page_number = page_num + 1
                    
                    chunks.extend(page_chunks)
        else:
            # Process entire document as one unit
            chunks = self.chunk_text(
                text=text,
                source_file=source_file,
                metadata=metadata
            )
        
        return chunks
    
    def _recursive_text_splitting(self, 
                                 text: str, 
                                 source_file: str,
                                 metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        Recursively split text using hierarchical separators.
        """
        # Define separators in order of preference
        separators = [
            "\n\n",  # Paragraph breaks
            "\n",    # Line breaks
            ". ",    # Sentence endings
            "! ",    # Exclamation sentences
            "? ",    # Question sentences
            "; ",    # Semicolons
            ", ",    # Commas
            " ",     # Spaces
            ""       # Character level (last resort)
        ]
        
        return self._split_with_separators(
            text, separators, source_file, metadata
        )
    
    def _split_with_separators(self, 
                              text: str, 
                              separators: List[str],
                              source_file: str,
                              metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """Split text using the given separators."""
        chunks = []
        
        # Base case: if text is small enough, return as chunk
        if self.count_tokens(text) <= self.chunk_size:
            chunk_id = f"{source_file}_chunk_{len(chunks)}"
            return [self._create_chunk(
                text=text,
                chunk_id=chunk_id,
                source_file=source_file,
                metadata=metadata
            )]
        
        # Try each separator
        for separator in separators:
            if separator in text:
                parts = text.split(separator)
                current_chunk = ""
                
                for part in parts:
                    # Check if adding this part would exceed chunk size
                    test_chunk = current_chunk
                    if current_chunk:
                        test_chunk += separator + part
                    else:
                        test_chunk = part
                    
                    if self.count_tokens(test_chunk) <= self.chunk_size:
                        current_chunk = test_chunk
                    else:
                        # Save current chunk if it has content
                        if current_chunk.strip():
                            chunk_id = f"{source_file}_chunk_{len(chunks)}"
                            chunks.append(self._create_chunk(
                                text=current_chunk.strip(),
                                chunk_id=chunk_id,
                                source_file=source_file,
                                metadata=metadata
                            ))
                        
                        # Start new chunk with overlap
                        if self.chunk_overlap > 0 and chunks:
                            overlap_text = self._get_overlap_text(current_chunk)
                            current_chunk = overlap_text + separator + part if overlap_text else part
                        else:
                            current_chunk = part
                
                # Add final chunk
                if current_chunk.strip():
                    chunk_id = f"{source_file}_chunk_{len(chunks)}"
                    chunks.append(self._create_chunk(
                        text=current_chunk.strip(),
                        chunk_id=chunk_id,
                        source_file=source_file,
                        metadata=metadata
                    ))
                
                return chunks
        
        # If no separators worked, force split by token count
        return self._force_split_by_tokens(text, source_file, metadata)
    
    def _get_overlap_text(self, text: str) -> str:
        """Get overlap text from the end of a chunk."""
        words = text.split()
        
        # Estimate words for overlap (rough approximation)
        overlap_words = max(1, self.chunk_overlap // 2)
        
        if len(words) <= overlap_words:
            return text
        
        return " ".join(words[-overlap_words:])
    
    def _force_split_by_tokens(self, 
                              text: str, 
                              source_file: str,
                              metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """Force split text by character count when no good separators found."""
        chunks = []
        
        # Estimate characters per token (rough approximation)
        chars_per_token = 4
        chunk_chars = self.chunk_size * chars_per_token
        overlap_chars = self.chunk_overlap * chars_per_token
        
        start = 0
        chunk_num = 0
        
        while start < len(text):
            end = start + chunk_chars
            
            # Try to break at word boundary
            if end < len(text):
                # Look back for a space
                for i in range(end, max(start + chunk_chars // 2, end - 100), -1):
                    if text[i] == ' ':
                        end = i
                        break
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunk_id = f"{source_file}_chunk_{chunk_num}"
                chunks.append(self._create_chunk(
                    text=chunk_text,
                    chunk_id=chunk_id,
                    source_file=source_file,
                    start_char=start,
                    end_char=end,
                    metadata=metadata
                ))
                chunk_num += 1
            
            # Move start position with overlap
            start = max(end - overlap_chars, start + 1)
            
            if start >= len(text):
                break
        
        return chunks
    
    def _create_chunk(self, 
                     text: str,
                     chunk_id: str,
                     source_file: str,
                     page_number: Optional[int] = None,
                     start_char: Optional[int] = None,
                     end_char: Optional[int] = None,
                     metadata: Optional[Dict[str, Any]] = None) -> Chunk:
        """Create a Chunk object with token count."""
        token_count = self.count_tokens(text)
        
        return Chunk(
            text=text,
            chunk_id=chunk_id,
            source_file=source_file,
            page_number=page_number,
            start_char=start_char,
            end_char=end_char,
            token_count=token_count,
            metadata=metadata or {}
        )


def create_text_chunker(chunk_size: int = None, chunk_overlap: int = None) -> TextChunker:
    """Factory function to create a text chunker."""
    return TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)