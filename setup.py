"""
Setup script for RAG Chat system.
Handles installation, dependency checking, and initial setup.
"""

import subprocess
import sys
import os
from pathlib import Path
import argparse

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def install_dependencies():
    """Install required dependencies."""
    print("📦 Installing dependencies...")
    
    try:
        # Upgrade pip first
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        
        # Install requirements
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        
        print("✅ Dependencies installed successfully")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def create_directories():
    """Create necessary directories."""
    print("📁 Creating directories...")
    
    directories = [
        "data",
        "data/chroma_db", 
        "data/conversations",
        "data/sessions",
        "uploads"
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {dir_path}")
    
    return True

def download_initial_models():
    """Download initial models for faster startup."""
    print("🤖 Downloading initial models...")
    
    try:
        # Import and initialize embeddings to download model
        sys.path.append("src")
        from src.embeddings import EmbeddingGenerator
        
        print("Downloading embedding model (all-MiniLM-L6-v2)...")
        generator = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
        
        # Test embedding to ensure model is working
        test_embedding = generator.encode_single("test")
        print(f"✅ Embedding model ready (dimension: {len(test_embedding)})")
        
        return True
        
    except Exception as e:
        print(f"⚠️  Model download failed: {e}")
        print("Models will be downloaded on first use")
        return True  # Not critical for setup

def run_tests():
    """Run basic system tests."""
    print("🧪 Running system tests...")
    
    try:
        # Run the test script
        result = subprocess.run([sys.executable, "test_rag_system.py"], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ All tests passed")
            return True
        else:
            print("⚠️  Some tests failed")
            print(result.stdout)
            return False
            
    except Exception as e:
        print(f"❌ Test execution failed: {e}")
        return False

def create_launch_script():
    """Create convenient launch scripts."""
    print("🚀 Creating launch scripts...")
    
    # Windows batch file
    batch_content = """@echo off
echo Starting RAG Chat System...
streamlit run ui/app.py
pause
"""
    
    with open("start_rag_chat.bat", "w") as f:
        f.write(batch_content)
    
    # Shell script for Unix-like systems
    shell_content = """#!/bin/bash
echo "Starting RAG Chat System..."
streamlit run ui/app.py
"""
    
    with open("start_rag_chat.sh", "w") as f:
        f.write(shell_content)
    
    # Make shell script executable
    try:
        os.chmod("start_rag_chat.sh", 0o755)
    except:
        pass  # Windows doesn't support chmod
    
    print("✅ Launch scripts created:")
    print("  - start_rag_chat.bat (Windows)")
    print("  - start_rag_chat.sh (Unix/Linux/Mac)")
    
    return True

def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup RAG Chat system")
    parser.add_argument("--skip-deps", action="store_true", help="Skip dependency installation")
    parser.add_argument("--skip-models", action="store_true", help="Skip model download")
    parser.add_argument("--skip-tests", action="store_true", help="Skip system tests")
    args = parser.parse_args()
    
    print("🚀 RAG Chat System Setup")
    print("=" * 40)
    
    success = True
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Create directories
    if not create_directories():
        success = False
    
    # Install dependencies
    if not args.skip_deps:
        if not install_dependencies():
            success = False
    else:
        print("⏭️  Skipping dependency installation")
    
    # Download models
    if not args.skip_models:
        if not download_initial_models():
            # Not critical, continue
            pass
    else:
        print("⏭️  Skipping model download")
    
    # Create launch scripts
    if not create_launch_script():
        # Not critical, continue
        pass
    
    # Run tests
    if not args.skip_tests:
        if not run_tests():
            print("⚠️  Tests failed, but setup continues")
    else:
        print("⏭️  Skipping system tests")
    
    # Final summary
    print("\n" + "=" * 40)
    if success:
        print("🎉 Setup completed successfully!")
        print("\nTo start the RAG Chat system:")
        print("1. Run: streamlit run ui/app.py")
        print("2. Or use: python start_rag_chat.bat (Windows)")
        print("3. Or use: ./start_rag_chat.sh (Unix/Linux/Mac)")
        print("\n📚 Upload documents and start chatting!")
    else:
        print("❌ Setup completed with errors")
        print("Please check the error messages above")
    
    return success

if __name__ == "__main__":
    main()