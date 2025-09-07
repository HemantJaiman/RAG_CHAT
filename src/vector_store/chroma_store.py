"""
ChromaDB vector store implementation for document embeddings.
Provides persistent storage and efficient similarity search.
"""

import logging
import os
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import uuid

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

from ..config import config
from ..document_processing.chunker import Chunk

logger = logging.getLogger(__name__)

class ChromaVectorStore:
    """Vector store implementation using ChromaDB."""
    
    def __init__(self, 
                 persist_directory: str = None,
                 collection_name: str = None,
                 embedding_function = None):
        """
        Initialize the ChromaDB vector store.
        
        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection
            embedding_function: Custom embedding function (optional)
        """
        self.persist_directory = persist_directory or config.vector_store.persist_directory
        self.collection_name = collection_name or config.vector_store.collection_name
        
        # Ensure persist directory exists
        os.makedirs(self.persist_directory, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Set up embedding function
        if embedding_function is None:
            # Use default sentence transformer embedding function
            self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=config.embedding.model_name
            )
        else:
            self.embedding_function = embedding_function
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(
                name=self.collection_name,
                embedding_function=self.embedding_function
            )
            logger.info(f"Loaded existing collection: {self.collection_name}")
        except ValueError:
            # Collection doesn't exist, create it
            self.collection = self.client.create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_function,
                metadata={"description": "RAG document chunks"}
            )
            logger.info(f"Created new collection: {self.collection_name}")
    
    def add_chunks(self, chunks: List[Chunk], embeddings: Optional[List[np.ndarray]] = None):
        """
        Add chunks to the vector store.
        
        Args:
            chunks: List of Chunk objects
            embeddings: Pre-computed embeddings (optional)
        """
        if not chunks:
            return
        
        # Prepare data for ChromaDB
        documents = []
        metadatas = []
        ids = []
        
        for chunk in chunks:
            documents.append(chunk.text)
            
            # Prepare metadata
            metadata = {
                'source_file': chunk.source_file,
                'chunk_id': chunk.chunk_id,
                'token_count': chunk.token_count or 0,
            }
            
            # Add optional fields
            if chunk.page_number is not None:
                metadata['page_number'] = chunk.page_number
            if chunk.start_char is not None:
                metadata['start_char'] = chunk.start_char
            if chunk.end_char is not None:
                metadata['end_char'] = chunk.end_char
            
            # Add custom metadata
            if chunk.metadata:
                metadata.update(chunk.metadata)
            
            metadatas.append(metadata)
            ids.append(chunk.chunk_id)
        
        try:
            if embeddings is not None:
                # Use provided embeddings
                embeddings_list = [emb.tolist() for emb in embeddings]
                self.collection.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids,
                    embeddings=embeddings_list
                )
            else:
                # Let ChromaDB generate embeddings
                self.collection.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids
                )
            
            logger.info(f"Added {len(chunks)} chunks to vector store")
            
        except Exception as e:
            logger.error(f"Error adding chunks to vector store: {e}")
            raise RuntimeError(f"Failed to add chunks: {e}")
    
    def similarity_search(self, 
                         query: str, 
                         k: int = 5,
                         filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using text query.
        
        Args:
            query: Search query text
            k: Number of results to return
            filter_dict: Optional metadata filters
            
        Returns:
            List of search results with documents and metadata
        """
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=k,
                where=filter_dict
            )
            
            # Format results
            formatted_results = []
            if results['documents'] and results['documents'][0]:
                for i in range(len(results['documents'][0])):
                    result = {
                        'document': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i] if results['metadatas'][0] else {},
                        'distance': results['distances'][0][i] if results['distances'][0] else 0,
                        'id': results['ids'][0][i]
                    }
                    formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error in similarity search: {e}")
            return []
    
    def similarity_search_with_embeddings(self, 
                                        query_embedding: np.ndarray,
                                        k: int = 5,
                                        filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using query embedding.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            filter_dict: Optional metadata filters
            
        Returns:
            List of search results
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=k,
                where=filter_dict
            )
            
            # Format results
            formatted_results = []
            if results['documents'] and results['documents'][0]:
                for i in range(len(results['documents'][0])):
                    result = {
                        'document': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i] if results['metadatas'][0] else {},
                        'distance': results['distances'][0][i] if results['distances'][0] else 0,
                        'id': results['ids'][0][i]
                    }
                    formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error in embedding similarity search: {e}")
            return []
    
    def get_by_ids(self, ids: List[str]) -> List[Dict[str, Any]]:
        """
        Retrieve chunks by their IDs.
        
        Args:
            ids: List of chunk IDs
            
        Returns:
            List of chunks
        """
        try:
            results = self.collection.get(ids=ids)
            
            formatted_results = []
            if results['documents']:
                for i in range(len(results['documents'])):
                    result = {
                        'document': results['documents'][i],
                        'metadata': results['metadatas'][i] if results['metadatas'] else {},
                        'id': results['ids'][i]
                    }
                    formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error retrieving by IDs: {e}")
            return []
    
    def delete_by_source(self, source_file: str):
        """
        Delete all chunks from a specific source file.
        
        Args:
            source_file: Name of the source file
        """
        try:
            # Get all chunks from this source
            results = self.collection.get(
                where={"source_file": source_file}
            )
            
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                logger.info(f"Deleted {len(results['ids'])} chunks from {source_file}")
            
        except Exception as e:
            logger.error(f"Error deleting chunks from {source_file}: {e}")
    
    def delete_by_ids(self, ids: List[str]):
        """
        Delete chunks by their IDs.
        
        Args:
            ids: List of chunk IDs to delete
        """
        try:
            self.collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} chunks")
            
        except Exception as e:
            logger.error(f"Error deleting chunks by IDs: {e}")
    
    def list_sources(self) -> List[str]:
        """
        Get list of all source files in the vector store.
        
        Returns:
            List of source file names
        """
        try:
            # Get all documents
            results = self.collection.get()
            
            sources = set()
            if results['metadatas']:
                for metadata in results['metadatas']:
                    if 'source_file' in metadata:
                        sources.add(metadata['source_file'])
            
            return sorted(list(sources))
            
        except Exception as e:
            logger.error(f"Error listing sources: {e}")
            return []
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the collection.
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            count = self.collection.count()
            sources = self.list_sources()
            
            return {
                'total_chunks': count,
                'source_files': len(sources),
                'source_file_names': sources,
                'collection_name': self.collection_name
            }
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {'error': str(e)}
    
    def clear_collection(self):
        """Clear all data from the collection."""
        try:
            # Delete the collection and recreate it
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_function,
                metadata={"description": "RAG document chunks"}
            )
            logger.info(f"Cleared collection: {self.collection_name}")
            
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")


def create_vector_store(persist_directory: str = None, 
                       collection_name: str = None) -> ChromaVectorStore:
    """
    Factory function to create a ChromaDB vector store.
    
    Args:
        persist_directory: Directory to persist the database
        collection_name: Name of the collection
        
    Returns:
        ChromaVectorStore instance
    """
    return ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name
    )