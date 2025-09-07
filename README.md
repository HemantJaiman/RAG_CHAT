# RAG Chat - Document Q&A System

A comprehensive RAG (Retrieval-Augmented Generation) system that allows users to upload documents and ask questions about their content through a conversational interface.

## Features

- **Multi-format Document Support**: PDF, Word, Excel, PowerPoint, and text files
- **Semantic Search**: Find relevant content using advanced embeddings
- **Conversational AI**: Chat-like interface with context awareness
- **Local Processing**: Runs entirely on your machine for privacy
- **Open Source**: Built with free, open-source components

## Quick Start

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**
   ```bash
   streamlit run ui/app.py
   ```

3. **Upload Documents**
   - Click "Upload Documents" in the sidebar
   - Select your PDF, Word, Excel, or text files
   - Wait for processing to complete

4. **Start Chatting**
   - Type your questions in the chat input
   - Get AI-powered answers based on your documents

## Project Structure

```
RAG_CHAT/
├── src/
│   ├── document_processing/    # Document extraction and chunking
│   ├── embeddings/            # Text embedding generation
│   ├── vector_store/          # ChromaDB integration
│   ├── llm/                   # Language model integration
│   ├── chat/                  # Conversation management
│   └── config.py              # Configuration settings
├── ui/                        # Streamlit web interface
├── data/                      # Vector database storage
├── uploads/                   # Uploaded documents
├── tests/                     # Unit tests
└── requirements.txt           # Python dependencies
```

## Architecture

The system follows a modular RAG architecture:

1. **Document Processing**: Extracts text from various file formats
2. **Text Chunking**: Splits documents into semantic chunks
3. **Embedding Generation**: Creates vector representations using sentence-transformers
4. **Vector Storage**: Stores embeddings in ChromaDB for fast retrieval
5. **Semantic Search**: Finds relevant chunks for user queries
6. **Answer Generation**: Uses local LLM to generate contextual responses
7. **Conversation Memory**: Maintains chat history for context

## Configuration

Edit `src/config.py` to customize:

- Document chunk size and overlap
- Embedding model selection
- LLM parameters
- Chat behavior

## Upgrading

The system is designed for easy upgrades:

- **Better LLMs**: Switch to Llama 2, Mistral, or commercial APIs
- **Cloud Deployment**: Move to AWS, GCP, or Azure
- **Advanced Features**: Add user authentication, citations, multi-language support

## License

Open source - feel free to modify and distribute.