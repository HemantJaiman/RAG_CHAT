"""
Example usage of the RAG Chat system programmatically.
Demonstrates how to use the system without the web interface.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.rag_pipeline import RAGPipeline

def main():
    """Example usage of RAG pipeline."""
    
    # Initialize the RAG pipeline
    print("🚀 Initializing RAG Pipeline...")
    pipeline = RAGPipeline(use_simple_llm=True)
    
    if not pipeline.initialize():
        print("❌ Failed to initialize pipeline")
        return
    
    print("✅ Pipeline initialized successfully!")
    
    # Example 1: Add a document from text content
    print("\n📄 Adding sample document...")
    
    sample_text = """
    Artificial Intelligence and Machine Learning
    
    Artificial Intelligence (AI) is a broad field of computer science that aims to create 
    systems capable of performing tasks that typically require human intelligence. These 
    tasks include learning, reasoning, problem-solving, perception, and language understanding.
    
    Machine Learning (ML) is a subset of AI that focuses on the development of algorithms 
    and statistical models that enable computers to improve their performance on a specific 
    task through experience, without being explicitly programmed for every scenario.
    
    Deep Learning is a specialized subset of machine learning that uses neural networks 
    with multiple layers (hence "deep") to model and understand complex patterns in data. 
    It has been particularly successful in areas such as image recognition, natural 
    language processing, and speech recognition.
    
    Key Applications:
    - Computer Vision: Image and video analysis
    - Natural Language Processing: Text understanding and generation
    - Robotics: Autonomous systems and decision making
    - Healthcare: Medical diagnosis and drug discovery
    - Finance: Fraud detection and algorithmic trading
    """
    
    result = pipeline.process_document(
        file_content=sample_text,
        filename="ai_ml_overview.txt"
    )
    
    if result['success']:
        print(f"✅ Document processed: {result['chunks_count']} chunks created")
    else:
        print(f"❌ Failed to process document: {result.get('error')}")
        return
    
    # Example 2: Ask questions
    print("\n💬 Asking questions...")
    
    questions = [
        "What is artificial intelligence?",
        "How is machine learning different from AI?", 
        "What are some applications of deep learning?",
        "Can you explain the key applications mentioned?"
    ]
    
    session_id = None
    
    for i, question in enumerate(questions, 1):
        print(f"\n--- Question {i} ---")
        print(f"Q: {question}")
        
        answer_result = pipeline.ask_question(
            question=question,
            session_id=session_id
        )
        
        # Get session ID from first response
        if session_id is None:
            session_id = answer_result.get('session_id')
        
        print(f"A: {answer_result['answer']}")
        print(f"Sources: {answer_result['num_sources']}")
        print(f"Confidence: {answer_result['confidence']:.2f}")
    
    # Example 3: Get system statistics
    print("\n📊 System Statistics...")
    stats = pipeline.get_system_stats()
    
    print(f"Documents in knowledge base: {stats['vector_store']['source_files']}")
    print(f"Total text chunks: {stats['vector_store']['total_chunks']}")
    print(f"Embedding model: {stats['embedding_model']['model_name']}")
    
    # Example 4: Document management
    print("\n📋 Document Management...")
    documents = pipeline.list_documents()
    print(f"Available documents: {documents}")
    
    # Example 5: Summarization
    if documents:
        print(f"\n📝 Summarizing document: {documents[0]}")
        summary = pipeline.summarize_document(documents[0])
        print(f"Summary: {summary}")
    
    print("\n🎉 Example completed successfully!")
    print("\nTry running the web interface with: streamlit run ui/app.py")

if __name__ == "__main__":
    main()