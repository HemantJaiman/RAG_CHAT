# RAG Chat - Document Q&A System

A comprehensive RAG (Retrieval-Augmented Generation) system that allows users to upload documents and ask questions about their content through a conversational interface.

![RAG Chat System](https://img.shields.io/badge/RAG-Chat-blue) ![Python](https://img.shields.io/badge/python-3.8+-green) ![Streamlit](https://img.shields.io/badge/streamlit-latest-red)

## 🌟 Features

### 📄 Multi-format Document Support
- **PDF Documents**: Extract text from PDF files using PyMuPDF
- **Word Documents**: Process DOCX files with python-docx
- **Excel Spreadsheets**: Extract data from XLSX files with openpyxl
- **PowerPoint Presentations**: Process PPTX files
- **Text Files**: Support for plain text documents

### 🧠 Advanced RAG Pipeline
- **Smart Text Chunking**: Intelligent document splitting with overlap
- **Semantic Embeddings**: High-quality embeddings using sentence-transformers
- **Vector Storage**: Persistent storage with ChromaDB
- **Semantic Search**: Find relevant content using advanced similarity search
- **Context-Aware Responses**: Generate answers using retrieved context

### 💬 Conversational Interface
- **Chat-like UI**: User-friendly Streamlit web interface
- **Conversation Memory**: Maintains context across multiple turns
- **Session Management**: Support for multiple conversation sessions
- **Source Citations**: Shows which documents were used for answers

### 🔒 Privacy & Performance
- **Local Processing**: Runs entirely on your machine for privacy
- **Open Source**: Built with free, open-source components
- **Scalable Architecture**: Easy to upgrade and extend

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd RAG_CHAT

# Run setup script (recommended)
python setup.py

# Or install manually
pip install -r requirements.txt
```

### 2. Launch the Application

```bash
# Method 1: Direct launch
streamlit run ui/app.py

# Method 2: Use launch scripts
# Windows:
start_rag_chat.bat

# Unix/Linux/Mac:
./start_rag_chat.sh
```

### 3. Start Using

1. **Upload Documents**: Use the sidebar to upload PDF, Word, Excel, or text files
2. **Wait for Processing**: The system will extract text and create embeddings
3. **Ask Questions**: Type questions about your documents in the chat interface
4. **Get Answers**: Receive AI-powered responses with source citations

## 📁 Project Structure

```
RAG_CHAT/
├── src/                          # Core system modules
│   ├── document_processing/      # Document extraction and chunking
│   │   ├── extractor.py         # Multi-format text extraction
│   │   └── chunker.py           # Intelligent text chunking
│   ├── embeddings/              # Text embedding generation
│   │   └── generator.py         # Sentence transformer integration
│   ├── vector_store/            # Vector database management
│   │   └── chroma_store.py      # ChromaDB integration
│   ├── llm/                     # Language model integration
│   │   ├── generator.py         # LLM response generation
│   │   └── prompts.py           # Prompt templates
│   ├── chat/                    # Conversation management
│   │   ├── memory.py            # Chat history and context
│   │   └── session.py           # Session management
│   ├── retriever.py             # Semantic search and retrieval
│   ├── rag_pipeline.py          # Main RAG orchestration
│   └── config.py                # System configuration
├── ui/                          # Web interface
│   └── app.py                   # Streamlit application
├── data/                        # Data storage
│   ├── chroma_db/              # Vector database files
│   ├── conversations/          # Chat history
│   └── sessions/               # Session data
├── uploads/                     # Uploaded documents
├── tests/                       # Unit tests
├── requirements.txt             # Python dependencies
├── setup.py                     # Setup and installation script
├── test_rag_system.py          # System validation tests
└── README.md                    # This file
```


## ⚙️ System Architecture

The RAG system follows a modular architecture with clear separation of concerns:

```mermaid
graph TB
    A[Document Upload] --> B[Document Processor]
    B --> C[Text Chunker]
    C --> D[Embedding Generator]
    D --> E[Vector Store]
    F[User Query] --> G[Retriever]
    E --> G
    G --> H[LLM Generator]
    H --> I[Response]
    J[Conversation Memory] --> H
    I --> J
```

### Core Components

1. **Document Processing**: Extracts text from various file formats
2. **Text Chunking**: Splits documents into semantic chunks with overlap
3. **Embedding Generation**: Creates vector representations using sentence-transformers
4. **Vector Storage**: Stores embeddings in ChromaDB for fast retrieval
5. **Semantic Search**: Finds relevant chunks for user queries
6. **Answer Generation**: Uses local LLM to generate contextual responses
7. **Conversation Memory**: Maintains chat history for context

## 🛠️ Technology Stack

### Core Technologies
- **Python 3.8+**: Programming language
- **Streamlit**: Web interface framework
- **ChromaDB**: Vector database for embeddings
- **Sentence Transformers**: Text embedding models

### Document Processing
- **PyMuPDF**: PDF text extraction
- **python-docx**: Word document processing
- **openpyxl**: Excel spreadsheet handling
- **python-pptx**: PowerPoint processing

### AI/ML Components
- **Transformers**: Hugging Face transformers library
- **PyTorch**: Machine learning framework
- **NLTK/spaCy**: Natural language processing

### Free & Open Source
- All components are free and open-source
- No API keys or commercial licenses required
- Complete local processing for privacy

## 📋 Requirements

### System Requirements
- **Python**: 3.8 or higher
- **RAM**: 4GB minimum, 8GB+ recommended
- **Storage**: 2GB for models and data
- **OS**: Windows, macOS, or Linux

### Optional (for better performance)
- **GPU**: CUDA-compatible GPU for faster processing
- **RAM**: 16GB+ for larger documents

## 🔧 Configuration

Customize the system by editing `src/config.py`:

```python
# Document processing settings
chunk_size = 500          # Tokens per chunk
chunk_overlap = 50        # Overlap between chunks

# Embedding model
embedding_model = "all-MiniLM-L6-v2"  # Fast and efficient

# LLM settings
max_tokens = 512          # Maximum response length
temperature = 0.7         # Response creativity

# Chat settings
max_history_length = 10   # Conversation turns to remember
context_window_size = 4000 # Context size for LLM
```

## 📖 Usage Guide

### Basic Usage

1. **Start the application**:
   ```bash
   streamlit run ui/app.py
   ```

2. **Upload documents**:
   - Click "Upload Documents" in the sidebar
   - Select your files (PDF, DOCX, XLSX, TXT, PPTX)
   - Click "Process Documents"

3. **Ask questions**:
   - Type your question in the chat input
   - Get AI-powered answers with source citations
   - Continue the conversation with follow-up questions

### Advanced Features

#### Multiple Document Queries
```
"Compare the findings in document A and document B"
"What are the common themes across all uploaded documents?"
```

#### Specific Document Targeting
```
"What does the financial report say about Q3 revenue?"
"Summarize the main points from the research paper"
```

#### Conversation Context
```
User: "What is machine learning?"
AI: "Machine learning is a subset of AI..."
User: "Can you give me examples?"  # Understands context
```

## 🧪 Testing

### Run System Tests
```bash
# Run comprehensive tests
python test_rag_system.py

# Run individual component tests
cd tests
python -m pytest
```

### Manual Testing
1. Upload a sample document
2. Ask questions about its content
3. Verify the responses are accurate
4. Check source citations

## 🚀 Deployment Options

### Local Development
```bash
streamlit run ui/app.py
```

### Docker Deployment
```dockerfile
# Create Dockerfile
FROM python:3.9
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py"]
```

### Cloud Deployment
- **Streamlit Cloud**: Direct deployment from GitHub
- **Heroku**: Web app hosting
- **AWS/GCP/Azure**: Full cloud infrastructure

## 🔮 Future Enhancements

### MVP+ Features
- [ ] Multi-user authentication
- [ ] Document version control
- [ ] Advanced search filters
- [ ] Export conversation history
- [ ] Batch document processing

### Advanced Features
- [ ] Hybrid search (semantic + keyword)
- [ ] Multi-language support
- [ ] Custom LLM fine-tuning
- [ ] Advanced citation tracking
- [ ] Document summarization
- [ ] Knowledge graph integration

### Enterprise Features
- [ ] SSO integration
- [ ] Advanced analytics
- [ ] Custom branding
- [ ] API endpoints
- [ ] Scalable deployment

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🆘 Support

### Common Issues

**Issue**: "Model download fails"
**Solution**: Check internet connection and try running setup.py again

**Issue**: "Out of memory errors"
**Solution**: Reduce chunk_size in config.py or use smaller documents

**Issue**: "Slow response times"
**Solution**: Consider using GPU acceleration or reducing context window size

### Getting Help

- Check the documentation
- Run the test script: `python test_rag_system.py`
- Create an issue on GitHub
- Review the logs for error details

## 🙏 Acknowledgments

- **Hugging Face**: For the transformers library and models
- **ChromaDB**: For the excellent vector database
- **Streamlit**: For the amazing web framework
- **Open Source Community**: For all the underlying libraries

---

**Built with ❤️ using open-source AI technologies**