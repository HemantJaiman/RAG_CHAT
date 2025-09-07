# Development Guide

## Development Setup

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Unix/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest black flake8 mypy
```

### 2. Project Structure

```
src/
├── document_processing/    # Document extraction and chunking
├── embeddings/            # Text embedding generation  
├── vector_store/          # Vector database operations
├── llm/                   # Language model integration
├── chat/                  # Conversation management
├── retriever.py           # Document retrieval logic
├── rag_pipeline.py        # Main orchestration
└── config.py              # Configuration management
```

## Development Workflow

### 1. Running Tests

```bash
# Run all tests
python test_rag_system.py

# Run unit tests (when available)
pytest tests/

# Run specific component tests
python -m pytest tests/test_document_processing.py
```

### 2. Code Quality

```bash
# Format code
black src/ ui/ tests/

# Check style
flake8 src/ ui/ tests/

# Type checking
mypy src/
```

### 3. Development Server

```bash
# Run Streamlit app in development mode
streamlit run ui/app.py --server.runOnSave true
```

## Adding New Features

### 1. Document Processors

To add support for new document types:

1. Add new extractor method in `src/document_processing/extractor.py`
2. Update `supported_extensions` in config
3. Add tests for the new format

```python
def _extract_from_new_format(self, file_path: Path) -> Dict:
    """Extract text from new format."""
    # Implementation here
    pass
```

### 2. Embedding Models

To add new embedding models:

1. Update `EMBEDDING_MODELS` in `src/embeddings/generator.py`
2. Test with different model architectures
3. Update configuration options

### 3. LLM Integration

To integrate new LLMs:

1. Add new generator class in `src/llm/generator.py`
2. Implement required interface methods
3. Update factory function

### 4. UI Components

To add new UI features:

1. Create new functions in `ui/app.py`
2. Follow Streamlit best practices
3. Maintain session state properly

## Configuration Management

### Environment Variables

```bash
# Optional environment variables
export RAG_MODEL_CACHE_DIR="/path/to/models"
export RAG_DATA_DIR="/path/to/data"
export RAG_LOG_LEVEL="INFO"
```

### Config File

Edit `src/config.py` for system-wide settings:

```python
@dataclass
class DocumentConfig:
    chunk_size: int = 500        # Adjust for your needs
    chunk_overlap: int = 50      # Context preservation
    supported_extensions: List[str] = ['.pdf', '.docx', ...]
```

## Performance Optimization

### 1. Memory Management

- Monitor memory usage with large documents
- Implement streaming for very large files
- Use batch processing for multiple documents

### 2. Speed Optimization

- Cache embeddings when possible
- Use smaller models for faster inference
- Implement async processing for uploads

### 3. GPU Acceleration

```python
# Enable GPU in config.py
embedding_config = EmbeddingConfig(
    device="cuda"  # or "auto" for auto-detection
)
```

## Debugging

### 1. Logging

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### 2. Common Issues

**ChromaDB Persistence Issues**:
- Check directory permissions
- Ensure consistent collection names
- Clear database if schema changes

**Memory Issues**:
- Reduce chunk size
- Use smaller embedding models
- Process documents individually

**Model Loading Issues**:
- Check internet connection
- Verify model cache directory
- Use simple LLM for testing

## Testing Strategy

### 1. Unit Tests

- Test individual components
- Mock external dependencies
- Focus on edge cases

### 2. Integration Tests

- Test component interactions
- Use small test documents
- Verify end-to-end workflows

### 3. Performance Tests

- Measure processing times
- Test with various document sizes
- Monitor memory usage

## Deployment

### 1. Local Deployment

```bash
# Basic local server
streamlit run ui/app.py --server.port 8501

# Production-like local server
streamlit run ui/app.py --server.headless true
```

### 2. Docker Deployment

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "ui/app.py", "--server.headless", "true"]
```

### 3. Cloud Deployment

- Use environment variables for configuration
- Implement health checks
- Set up proper logging
- Configure resource limits

## Contributing Guidelines

### 1. Code Style

- Follow PEP 8
- Use type hints
- Write descriptive docstrings
- Keep functions focused and small

### 2. Documentation

- Update README for user-facing changes
- Document configuration options
- Include examples for new features
- Update this development guide

### 3. Testing

- Add tests for new features
- Ensure existing tests pass
- Include integration tests
- Test with various document types

### 4. Pull Requests

- Create feature branches
- Write clear commit messages
- Include test cases
- Update documentation
- Request code review

## Troubleshooting

### Common Development Issues

1. **Import Errors**: Check Python path and virtual environment
2. **Model Download Failures**: Verify internet and disk space
3. **Port Conflicts**: Use different port for Streamlit
4. **Database Locks**: Restart application or clear ChromaDB

### Getting Help

- Check existing issues and documentation
- Run diagnostic tests
- Enable debug logging
- Create minimal reproduction cases