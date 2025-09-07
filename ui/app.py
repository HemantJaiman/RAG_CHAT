"""
Streamlit web interface for RAG Chat system.
Provides a user-friendly interface for document upload and chat functionality.
"""

import streamlit as st
import sys
import os
from pathlib import Path
import logging
from typing import List, Dict, Any
import time

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.config import config
from src.document_processing import DocumentProcessor, TextChunker
from src.embeddings import EmbeddingGenerator
from src.vector_store import ChromaVectorStore
from src.retriever import DocumentRetriever
from src.llm import LLMGenerator, PromptTemplates
from src.chat import ConversationMemory, SessionManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Streamlit
st.set_page_config(
    page_title="RAG Chat - Document Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

class RAGChatApp:
    """Main application class for RAG Chat system."""
    
    def __init__(self):
        """Initialize the RAG Chat application."""
        self.init_session_state()
        self.init_components()
    
    def init_session_state(self):
        """Initialize Streamlit session state."""
        if 'initialized' not in st.session_state:
            st.session_state.initialized = False
            st.session_state.session_id = None
            st.session_state.conversation_memory = None
            st.session_state.uploaded_files = []
            st.session_state.processing_status = ""
            st.session_state.chat_history = []
    
    def init_components(self):
        """Initialize RAG components."""
        try:
            if not st.session_state.initialized:
                with st.spinner("Initializing RAG system..."):
                    # Initialize components
                    self.document_processor = DocumentProcessor()
                    self.text_chunker = TextChunker()
                    
                    # Use simple LLM initially to avoid heavy model loading
                    self.llm_generator = LLMGenerator(use_simple=True)
                    
                    # Initialize embeddings and vector store
                    self.embedding_generator = EmbeddingGenerator()
                    self.vector_store = ChromaVectorStore()
                    self.retriever = DocumentRetriever(
                        vector_store=self.vector_store,
                        embedding_generator=self.embedding_generator
                    )
                    
                    # Initialize session manager and conversation memory
                    self.session_manager = SessionManager()
                    
                    if not st.session_state.session_id:
                        st.session_state.session_id = self.session_manager.create_session()
                    
                    st.session_state.conversation_memory = self.session_manager.get_session(
                        st.session_state.session_id
                    )
                    
                    st.session_state.initialized = True
                    st.success("RAG system initialized successfully!")
            
            else:
                # Components already initialized
                self.document_processor = DocumentProcessor()
                self.text_chunker = TextChunker()
                self.llm_generator = LLMGenerator(use_simple=True)
                self.embedding_generator = EmbeddingGenerator()
                self.vector_store = ChromaVectorStore()
                self.retriever = DocumentRetriever(
                    vector_store=self.vector_store,
                    embedding_generator=self.embedding_generator
                )
                self.session_manager = SessionManager()
                
        except Exception as e:
            st.error(f"Error initializing RAG system: {e}")
            logger.error(f"Initialization error: {e}")
    
    def render_sidebar(self):
        """Render the sidebar with file upload and controls."""
        st.sidebar.title("📚 RAG Chat")
        st.sidebar.markdown("Upload documents and ask questions!")
        
        # File upload section
        st.sidebar.header("📄 Upload Documents")
        
        uploaded_files = st.sidebar.file_uploader(
            "Choose files",
            type=['pdf', 'docx', 'xlsx', 'txt', 'pptx'],
            accept_multiple_files=True,
            help="Upload PDF, Word, Excel, PowerPoint, or text files"
        )
        
        if uploaded_files:
            st.sidebar.write(f"**{len(uploaded_files)} file(s) selected:**")
            for file in uploaded_files:
                st.sidebar.write(f"• {file.name} ({file.size} bytes)")
            
            if st.sidebar.button("🔄 Process Documents", use_container_width=True):
                self.process_documents(uploaded_files)
        
        # Document management
        st.sidebar.header("📊 Document Status")
        stats = self.vector_store.get_collection_stats()
        
        st.sidebar.metric("Documents Processed", stats.get('source_files', 0))
        st.sidebar.metric("Text Chunks", stats.get('total_chunks', 0))
        
        if stats.get('source_file_names'):
            with st.sidebar.expander("📋 Loaded Documents"):
                for doc in stats['source_file_names']:
                    st.write(f"• {doc}")
        
        # Chat controls
        st.sidebar.header("💬 Chat Controls")
        
        if st.sidebar.button("🗑️ Clear Chat", use_container_width=True):
            if st.session_state.conversation_memory:
                st.session_state.conversation_memory.clear_history()
            st.session_state.chat_history = []
            st.rerun()
        
        if st.sidebar.button("🔄 New Session", use_container_width=True):
            st.session_state.session_id = self.session_manager.create_session()
            st.session_state.conversation_memory = self.session_manager.get_session(
                st.session_state.session_id
            )
            st.session_state.chat_history = []
            st.rerun()
        
        # System information
        with st.sidebar.expander("⚙️ System Information"):
            embedding_info = self.embedding_generator.get_model_info()
            st.write(f"**Embedding Model:** {embedding_info.get('model_name', 'Unknown')}")
            st.write(f"**Device:** {embedding_info.get('device', 'Unknown')}")
            st.write(f"**Session ID:** {st.session_state.session_id[:8]}...")
    
    def process_documents(self, uploaded_files: List):
        """Process uploaded documents."""
        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()
        
        try:
            total_files = len(uploaded_files)
            processed_count = 0
            
            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing {uploaded_file.name}...")
                
                # Extract text from document
                result = self.document_processor.process_uploaded_file(uploaded_file)
                
                # Chunk the text
                chunks = self.text_chunker.chunk_document(result)
                
                if chunks:
                    # Generate embeddings
                    embeddings = self.embedding_generator.encode_chunks(chunks)
                    
                    # Store in vector database
                    self.vector_store.add_chunks(chunks, embeddings)
                    
                    processed_count += 1
                
                # Update progress
                progress_bar.progress((i + 1) / total_files)
            
            status_text.text(f"✅ Processed {processed_count}/{total_files} documents")
            time.sleep(1)
            status_text.empty()
            progress_bar.empty()
            
            st.sidebar.success(f"Successfully processed {processed_count} documents!")
            
        except Exception as e:
            st.sidebar.error(f"Error processing documents: {e}")
            logger.error(f"Document processing error: {e}")
    
    def render_chat_interface(self):
        """Render the main chat interface."""
        st.title("💬 Chat with Your Documents")
        
        # Display chat history
        chat_container = st.container()
        
        with chat_container:
            if st.session_state.conversation_memory:
                messages = st.session_state.conversation_memory.get_recent_messages()
                
                for message in messages:
                    if message.role == "user":
                        with st.chat_message("user"):
                            st.write(message.content)
                    else:
                        with st.chat_message("assistant"):
                            st.write(message.content)
            
            # Show welcome message if no conversation
            if not st.session_state.conversation_memory or not st.session_state.conversation_memory.messages:
                with st.chat_message("assistant"):
                    st.write("👋 Hello! I'm your document assistant. Upload some documents and ask me questions about them!")
        
        # Chat input
        if question := st.chat_input("Ask a question about your documents..."):
            self.handle_user_question(question)
    
    def handle_user_question(self, question: str):
        """Handle user question and generate response."""
        if not question.strip():
            return
        
        # Add user message to chat
        with st.chat_message("user"):
            st.write(question)
        
        # Add to conversation memory
        if st.session_state.conversation_memory:
            st.session_state.conversation_memory.add_message("user", question)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Check if we have any documents
                    stats = self.vector_store.get_collection_stats()
                    
                    if stats.get('total_chunks', 0) == 0:
                        response = "I don't have any documents to search through yet. Please upload some documents first using the sidebar."
                    else:
                        # Retrieve relevant context
                        context, sources = self.retriever.get_context_for_query(question)
                        
                        if not context:
                            response = "I couldn't find relevant information in your documents to answer this question."
                        else:
                            # Get conversation history for context
                            chat_history = ""
                            if st.session_state.conversation_memory:
                                chat_history = st.session_state.conversation_memory.get_conversation_context()
                            
                            # Generate answer using LLM
                            response = self.llm_generator.answer_question(
                                question=question,
                                context=context,
                                chat_history=chat_history,
                                prompt_template="conversational_rag"
                            )
                            
                            # Add source information
                            if sources:
                                response += "\\n\\n**Sources:**"
                                for source in sources[:3]:  # Show top 3 sources
                                    source_info = source.get('metadata', {})
                                    filename = source_info.get('source_file', 'Unknown')
                                    page = source_info.get('page_number', '')
                                    page_info = f" (Page {page})" if page else ""
                                    response += f"\\n• {filename}{page_info}"
                    
                    # Display response
                    st.write(response)
                    
                    # Add to conversation memory
                    if st.session_state.conversation_memory:
                        st.session_state.conversation_memory.add_message("assistant", response)
                        
                        # Also add as a turn if we have context
                        if 'context' in locals() and 'sources' in locals():
                            st.session_state.conversation_memory.add_turn(
                                question=question,
                                answer=response,
                                context_used=[context] if context else [],
                                sources=sources
                            )
                
                except Exception as e:
                    error_response = f"I apologize, but I encountered an error: {str(e)}"
                    st.error(error_response)
                    logger.error(f"Error handling question: {e}")
                    
                    # Add error to conversation memory
                    if st.session_state.conversation_memory:
                        st.session_state.conversation_memory.add_message("assistant", error_response)
        
        # Rerun to refresh the chat
        st.rerun()
    
    def render_footer(self):
        """Render footer information."""
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**RAG Chat System**")
            st.markdown("Built with Streamlit & Open Source AI")
        
        with col2:
            if st.session_state.conversation_memory:
                stats = st.session_state.conversation_memory.get_statistics()
                st.markdown(f"**Session Stats**")
                st.markdown(f"Messages: {stats.get('total_messages', 0)}")
                st.markdown(f"Turns: {stats.get('total_turns', 0)}")
        
        with col3:
            vector_stats = self.vector_store.get_collection_stats()
            st.markdown("**System Status**")
            st.markdown(f"Documents: {vector_stats.get('source_files', 0)}")
            st.markdown(f"Chunks: {vector_stats.get('total_chunks', 0)}")
    
    def run(self):
        """Run the Streamlit application."""
        self.render_sidebar()
        self.render_chat_interface()
        self.render_footer()


def main():
    """Main application entry point."""
    app = RAGChatApp()
    app.run()


if __name__ == "__main__":
    main()