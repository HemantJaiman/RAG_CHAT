"""
Main RAG pipeline that integrates all components.
Provides a high-level interface for document processing and question answering.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from .config import config
from .document_processing import DocumentProcessor, TextChunker, create_document_processor, create_text_chunker
from .embeddings import EmbeddingGenerator, create_embedding_generator
from .vector_store import ChromaVectorStore, create_vector_store
from .retriever import DocumentRetriever, create_retriever
from .llm import LLMGenerator, PromptTemplates, create_llm_generator
from .chat import ConversationMemory, SessionManager, create_conversation_memory, create_session_manager

logger = logging.getLogger(__name__)

class RAGPipeline:
    """Complete RAG pipeline integrating all components."""
    
    def __init__(self, 
                 use_simple_llm: bool = True,
                 persist_directory: str = None,
                 collection_name: str = None):
        """
        Initialize the RAG pipeline.
        
        Args:
            use_simple_llm: Whether to use simple LLM for faster startup
            persist_directory: Directory for vector store persistence
            collection_name: Name of the vector store collection
        """
        self.use_simple_llm = use_simple_llm
        self.initialized = False
        
        # Component instances
        self.document_processor = None
        self.text_chunker = None
        self.embedding_generator = None
        self.vector_store = None
        self.retriever = None
        self.llm_generator = None
        self.session_manager = None
        
        # Configuration overrides
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        logger.info("RAG Pipeline created, call initialize() to set up components")
    
    def initialize(self) -> bool:
        """
        Initialize all RAG components.
        
        Returns:
            True if initialization successful
        """
        try:
            logger.info("Initializing RAG Pipeline components...")
            
            # Document processing
            self.document_processor = create_document_processor()
            self.text_chunker = create_text_chunker()
            logger.info("✓ Document processing components initialized")
            
            # Embeddings
            self.embedding_generator = create_embedding_generator()
            logger.info("✓ Embedding generator initialized")
            
            # Vector store
            self.vector_store = create_vector_store(
                persist_directory=self.persist_directory,
                collection_name=self.collection_name
            )
            logger.info("✓ Vector store initialized")
            
            # Retriever
            self.retriever = create_retriever(
                vector_store=self.vector_store,
                embedding_generator=self.embedding_generator
            )
            logger.info("✓ Document retriever initialized")
            
            # LLM
            self.llm_generator = create_llm_generator(use_simple=self.use_simple_llm)
            logger.info("✓ LLM generator initialized")
            
            # Session management
            self.session_manager = create_session_manager()
            logger.info("✓ Session manager initialized")
            
            self.initialized = True
            logger.info("🚀 RAG Pipeline fully initialized!")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG Pipeline: {e}")
            self.initialized = False
            return False
    
    def process_document(self, 
                        file_path: str = None,
                        uploaded_file = None,
                        file_content: str = None,
                        filename: str = None) -> Dict[str, Any]:
        """
        Process a document and add it to the knowledge base.
        
        Args:
            file_path: Path to document file
            uploaded_file: Streamlit uploaded file object
            file_content: Raw text content
            filename: Name for the document
            
        Returns:
            Processing result dictionary
        """
        if not self.initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        try:
            # Extract text from document
            if file_path:
                result = self.document_processor.extract_text(file_path)
            elif uploaded_file:
                result = self.document_processor.process_uploaded_file(uploaded_file)
            elif file_content and filename:
                # Create a mock result for raw text
                result = {
                    'text': file_content,
                    'pages': [file_content],
                    'page_count': 1,
                    'metadata': {
                        'filename': filename,
                        'file_size': len(file_content),
                        'file_type': '.txt'
                    }
                }
            else:
                raise ValueError("Must provide either file_path, uploaded_file, or file_content+filename")
            
            # Chunk the document
            chunks = self.text_chunker.chunk_document(result)
            
            if not chunks:
                return {
                    'success': False,
                    'error': 'No text chunks generated from document',
                    'chunks_count': 0
                }
            
            # Generate embeddings
            embeddings = self.embedding_generator.encode_chunks(chunks)
            
            # Store in vector database
            self.vector_store.add_chunks(chunks, embeddings)
            
            return {
                'success': True,
                'filename': result['metadata']['filename'],
                'chunks_count': len(chunks),
                'total_text_length': len(result['text']),
                'metadata': result['metadata']
            }
            
        except Exception as e:
            logger.error(f"Error processing document: {e}")
            return {
                'success': False,
                'error': str(e),
                'chunks_count': 0
            }
    
    def process_multiple_documents(self, 
                                 file_paths: List[str] = None,
                                 uploaded_files: List = None) -> List[Dict[str, Any]]:
        """
        Process multiple documents.
        
        Args:
            file_paths: List of file paths
            uploaded_files: List of uploaded file objects
            
        Returns:
            List of processing results
        """
        results = []
        
        if file_paths:
            for file_path in file_paths:
                result = self.process_document(file_path=file_path)
                results.append(result)
        
        if uploaded_files:
            for uploaded_file in uploaded_files:
                result = self.process_document(uploaded_file=uploaded_file)
                results.append(result)
        
        return results
    
    def ask_question(self, 
                    question: str,
                    session_id: str = None,
                    max_context_length: int = 4000,
                    k_documents: int = 5,
                    include_sources: bool = True) -> Dict[str, Any]:
        """
        Ask a question and get an answer based on the knowledge base.
        
        Args:
            question: User's question
            session_id: Conversation session ID
            max_context_length: Maximum context length in tokens
            k_documents: Number of documents to retrieve
            include_sources: Whether to include source information
            
        Returns:
            Answer dictionary with response and metadata
        """
        if not self.initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        try:
            # Get or create conversation memory
            if session_id:
                conversation_memory = self.session_manager.get_session(session_id)
                if not conversation_memory:
                    session_id = self.session_manager.create_session()
                    conversation_memory = self.session_manager.get_session(session_id)
            else:
                conversation_memory = create_conversation_memory()
            
            # Check if we have any documents
            stats = self.vector_store.get_collection_stats()
            if stats.get('total_chunks', 0) == 0:
                return {
                    'answer': "I don't have any documents to search through yet. Please upload some documents first.",
                    'sources': [],
                    'context_used': "",
                    'session_id': session_id,
                    'confidence': 0.0
                }
            
            # Retrieve relevant context
            context, sources = self.retriever.get_context_for_query(
                question, 
                max_tokens=max_context_length,
                k=k_documents
            )
            
            if not context:
                return {
                    'answer': "I couldn't find relevant information in your documents to answer this question.",
                    'sources': [],
                    'context_used': "",
                    'session_id': session_id,
                    'confidence': 0.0
                }
            
            # Get conversation history
            chat_history = ""
            if conversation_memory:
                chat_history = conversation_memory.get_conversation_context()
            
            # Generate answer
            if chat_history:
                prompt_template = "conversational_rag"
                answer = self.llm_generator.answer_question(
                    question=question,
                    context=context,
                    chat_history=chat_history,
                    prompt_template=prompt_template
                )
            else:
                prompt_template = "basic_rag"
                answer = self.llm_generator.answer_question(
                    question=question,
                    context=context,
                    prompt_template=prompt_template
                )
            
            # Calculate confidence (simple heuristic)
            confidence = min(len(sources) / k_documents, 1.0) if sources else 0.0
            
            # Add to conversation memory
            if conversation_memory:
                conversation_memory.add_turn(
                    question=question,
                    answer=answer,
                    context_used=[context],
                    sources=sources
                )
            
            # Format response
            response = {
                'answer': answer,
                'sources': sources if include_sources else [],
                'context_used': context,
                'session_id': session_id,
                'confidence': confidence,
                'num_sources': len(sources)
            }
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing question: {e}")
            return {
                'answer': f"I apologize, but I encountered an error: {str(e)}",
                'sources': [],
                'context_used': "",
                'session_id': session_id,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def summarize_document(self, filename: str, max_length: int = 200) -> str:
        """
        Summarize a specific document.
        
        Args:
            filename: Name of the document to summarize
            max_length: Maximum summary length
            
        Returns:
            Document summary
        """
        if not self.initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        try:
            # Get all chunks for this document
            filter_dict = {"source_file": filename}
            results = self.vector_store.collection.get(where=filter_dict)
            
            if not results['documents']:
                return f"No document found with filename: {filename}"
            
            # Combine all text from the document
            full_text = "\n\n".join(results['documents'])
            
            # Generate summary
            summary = self.llm_generator.summarize_document(full_text, max_length)
            return summary
            
        except Exception as e:
            logger.error(f"Error summarizing document {filename}: {e}")
            return f"Error generating summary: {str(e)}"
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get comprehensive system statistics."""
        if not self.initialized:
            return {'error': 'Pipeline not initialized'}
        
        try:
            vector_stats = self.vector_store.get_collection_stats()
            retriever_stats = self.retriever.get_stats()
            session_stats = self.session_manager.get_session_stats()
            
            return {
                'pipeline_initialized': self.initialized,
                'vector_store': vector_stats,
                'retriever': retriever_stats,
                'sessions': session_stats,
                'embedding_model': self.embedding_generator.get_model_info(),
                'llm_model': self.llm_generator.get_model_info() if hasattr(self.llm_generator, 'get_model_info') else {'type': 'Simple LLM'}
            }
            
        except Exception as e:
            logger.error(f"Error getting system stats: {e}")
            return {'error': str(e)}
    
    def clear_knowledge_base(self):
        """Clear all documents from the knowledge base."""
        if not self.initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        try:
            self.vector_store.clear_collection()
            logger.info("Knowledge base cleared")
        except Exception as e:
            logger.error(f"Error clearing knowledge base: {e}")
            raise
    
    def list_documents(self) -> List[str]:
        """Get list of all documents in the knowledge base."""
        if not self.initialized:
            return []
        
        try:
            return self.vector_store.list_sources()
        except Exception as e:
            logger.error(f"Error listing documents: {e}")
            return []
    
    def delete_document(self, filename: str):
        """Delete a specific document from the knowledge base."""
        if not self.initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        try:
            self.vector_store.delete_by_source(filename)
            logger.info(f"Deleted document: {filename}")
        except Exception as e:
            logger.error(f"Error deleting document {filename}: {e}")
            raise


def create_rag_pipeline(use_simple_llm: bool = True, **kwargs) -> RAGPipeline:
    """
    Factory function to create a RAG pipeline.
    
    Args:
        use_simple_llm: Whether to use simple LLM
        **kwargs: Additional arguments for RAGPipeline
        
    Returns:
        RAGPipeline instance
    """
    return RAGPipeline(use_simple_llm=use_simple_llm, **kwargs)