"""
Test script for RAG Chat system.
Tests basic functionality without requiring heavy model downloads.
"""

import sys
import os
from pathlib import Path
import tempfile
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_document_processing():
    """Test document processing functionality."""
    print("🔍 Testing Document Processing...")
    
    try:
        from src.document_processing import DocumentProcessor, TextChunker
        
        # Create test document
        test_content = """
        RAG Systems: A Comprehensive Guide
        
        Retrieval-Augmented Generation (RAG) is a powerful technique that combines 
        information retrieval with language generation. It works by first retrieving 
        relevant information from a knowledge base, then using that information to 
        generate more accurate and contextual responses.
        
        Key Components:
        1. Document Processing: Extracting and chunking text
        2. Embeddings: Converting text to vector representations
        3. Vector Store: Storing and searching embeddings
        4. Retriever: Finding relevant information
        5. Generator: Creating responses
        
        RAG systems are particularly useful for question-answering tasks where 
        the model needs access to external knowledge.
        """
        
        # Test text processing
        processor = DocumentProcessor()
        chunker = TextChunker()
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(test_content)
            temp_path = f.name
        
        try:
            # Test extraction
            result = processor.extract_text(temp_path)
            print(f"✓ Extracted {len(result['text'])} characters")
            print(f"✓ Found {result['page_count']} pages")
            
            # Test chunking
            chunks = chunker.chunk_document(result)
            print(f"✓ Created {len(chunks)} chunks")
            
            for i, chunk in enumerate(chunks[:2]):  # Show first 2 chunks
                print(f"  Chunk {i+1}: {len(chunk.text)} chars, {chunk.token_count} tokens")
            
            return True
            
        finally:
            # Clean up
            os.unlink(temp_path)
            
    except Exception as e:
        print(f"❌ Document processing test failed: {e}")
        return False

def test_embeddings():
    """Test embedding generation."""
    print("\n🔍 Testing Embeddings...")
    
    try:
        from src.embeddings import EmbeddingGenerator
        
        # Use lightweight model for testing
        generator = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
        
        test_texts = [
            "RAG systems combine retrieval and generation",
            "Vector databases store embedding representations",
            "Natural language processing enables AI understanding"
        ]
        
        # Test single encoding
        embedding = generator.encode_single(test_texts[0])
        print(f"✓ Generated embedding with {len(embedding)} dimensions")
        
        # Test batch encoding
        embeddings = generator.encode_batch(test_texts)
        print(f"✓ Generated {len(embeddings)} embeddings")
        
        # Test similarity
        sim = generator.similarity(embeddings[0], embeddings[1])
        print(f"✓ Calculated similarity: {sim:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Embeddings test failed: {e}")
        return False

def test_vector_store():
    """Test vector store functionality."""
    print("\n🔍 Testing Vector Store...")
    
    try:
        from src.vector_store import ChromaVectorStore
        from src.document_processing import Chunk
        from datetime import datetime
        import tempfile
        import shutil
        
        # Create temporary directory for test
        temp_dir = tempfile.mkdtemp()
        
        try:
            # Initialize vector store
            vector_store = ChromaVectorStore(
                persist_directory=temp_dir,
                collection_name="test_collection"
            )
            
            # Create test chunks
            test_chunks = [
                Chunk(
                    text="RAG systems are powerful AI architectures",
                    chunk_id="test_chunk_1",
                    source_file="test_doc.txt",
                    token_count=8
                ),
                Chunk(
                    text="Vector databases enable semantic search",
                    chunk_id="test_chunk_2", 
                    source_file="test_doc.txt",
                    token_count=6
                )
            ]
            
            # Add chunks (ChromaDB will generate embeddings)
            vector_store.add_chunks(test_chunks)
            print(f"✓ Added {len(test_chunks)} chunks to vector store")
            
            # Test search
            results = vector_store.similarity_search("AI systems", k=2)
            print(f"✓ Found {len(results)} similar documents")
            
            # Test stats
            stats = vector_store.get_collection_stats()
            print(f"✓ Collection stats: {stats['total_chunks']} chunks, {stats['source_files']} files")
            
            return True
            
        finally:
            # Clean up
            shutil.rmtree(temp_dir, ignore_errors=True)
            
    except Exception as e:
        print(f"❌ Vector store test failed: {e}")
        return False

def test_simple_rag_pipeline():
    """Test the complete RAG pipeline with simple components."""
    print("\n🔍 Testing RAG Pipeline...")
    
    try:
        from src.rag_pipeline import RAGPipeline
        import tempfile
        
        # Initialize pipeline with simple LLM
        pipeline = RAGPipeline(use_simple_llm=True)
        
        if not pipeline.initialize():
            print("❌ Failed to initialize pipeline")
            return False
        
        print("✓ Pipeline initialized successfully")
        
        # Test document processing
        test_content = """
        Artificial Intelligence (AI) is a broad field of computer science focused on 
        creating systems capable of performing tasks that typically require human intelligence.
        
        Machine Learning is a subset of AI that enables computers to learn and improve 
        from experience without being explicitly programmed.
        
        Deep Learning is a specialized area of machine learning that uses neural networks 
        with multiple layers to model and understand complex patterns.
        """
        
        # Process test document
        result = pipeline.process_document(
            file_content=test_content,
            filename="ai_basics.txt"
        )
        
        if result['success']:
            print(f"✓ Processed document: {result['chunks_count']} chunks created")
        else:
            print(f"❌ Failed to process document: {result.get('error', 'Unknown error')}")
            return False
        
        # Test question answering
        question = "What is machine learning?"
        answer_result = pipeline.ask_question(question)
        
        print(f"✓ Question: {question}")
        print(f"✓ Answer: {answer_result['answer'][:100]}...")
        print(f"✓ Sources found: {answer_result['num_sources']}")
        print(f"✓ Confidence: {answer_result['confidence']:.2f}")
        
        # Test system stats
        stats = pipeline.get_system_stats()
        print(f"✓ System stats: {stats['vector_store']['total_chunks']} chunks in knowledge base")
        
        return True
        
    except Exception as e:
        print(f"❌ RAG pipeline test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 Starting RAG System Tests\n")
    
    tests = [
        ("Document Processing", test_document_processing),
        ("Embeddings", test_embeddings), 
        ("Vector Store", test_vector_store),
        ("RAG Pipeline", test_simple_rag_pipeline)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*50)
    print("📊 TEST RESULTS")
    print("="*50)
    
    passed = 0
    for test_name, success in results:
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{test_name:20} {status}")
        if success:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\n🎉 All tests passed! RAG system is working correctly.")
        print("\nTo start the web interface, run:")
        print("streamlit run ui/app.py")
    else:
        print(f"\n⚠️  {len(results) - passed} test(s) failed. Check the error messages above.")
    
    return passed == len(results)

if __name__ == "__main__":
    main()