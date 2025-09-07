"""
LLM module for RAG Chat system.
Handles integration with various language models for answer generation.
"""

from .generator import LLMGenerator, create_llm_generator
from .prompts import PromptTemplates

__all__ = [
    'LLMGenerator',
    'create_llm_generator', 
    'PromptTemplates'
]