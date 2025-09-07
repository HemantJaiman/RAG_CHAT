"""
LLM generator for RAG system.
Supports multiple local and cloud-based language models.
"""

import logging
from typing import List, Dict, Any, Optional, Iterator
import torch

# For Hugging Face transformers
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    pipeline,
    TextStreamer
)

from ..config import config
from .prompts import PromptTemplates

logger = logging.getLogger(__name__)

class LLMGenerator:
    """Language model generator for answering questions."""
    
    def __init__(self, 
                 model_name: str = None,
                 device: str = None,
                 max_tokens: int = None,
                 temperature: float = None,
                 use_8bit: bool = False):
        """
        Initialize the LLM generator.
        
        Args:
            model_name: Name/path of the model
            device: Device to run on ('cpu', 'cuda', 'auto')
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            use_8bit: Whether to use 8-bit quantization
        """
        self.model_name = model_name or config.llm.model_name
        self.device = device or config.llm.device
        self.max_tokens = max_tokens or config.llm.max_tokens
        self.temperature = temperature or config.llm.temperature
        self.use_8bit = use_8bit
        
        # Auto-detect device
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif self.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, falling back to CPU")
            self.device = "cpu"
        
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        
        self._load_model()
    
    def _load_model(self):
        """Load the language model and tokenizer."""
        try:
            logger.info(f"Loading model: {self.model_name} on {self.device}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            # Set pad token if not exists
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Model loading kwargs
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
            }
            
            # Add 8-bit quantization if requested and available
            if self.use_8bit and self.device == "cuda":
                try:
                    model_kwargs["load_in_8bit"] = True
                    logger.info("Using 8-bit quantization")
                except Exception as e:
                    logger.warning(f"8-bit quantization failed, using regular loading: {e}")
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs
            )
            
            if not self.use_8bit:
                self.model.to(self.device)
            
            # Create text generation pipeline
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            )
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {e}")
            raise RuntimeError(f"Could not initialize LLM: {e}")
    
    def generate(self, 
                prompt: str, 
                max_new_tokens: int = None,
                temperature: float = None,
                do_sample: bool = True,
                top_p: float = 0.9,
                top_k: int = 50,
                repetition_penalty: float = 1.1) -> str:
        """
        Generate text response for a given prompt.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum new tokens to generate
            temperature: Sampling temperature
            do_sample: Whether to use sampling
            top_p: Top-p (nucleus) sampling parameter
            top_k: Top-k sampling parameter
            repetition_penalty: Repetition penalty
            
        Returns:
            Generated text response
        """
        max_new_tokens = max_new_tokens or self.max_tokens
        temperature = temperature or self.temperature
        
        try:
            # Generate response
            outputs = self.pipeline(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.eos_token_id,
                return_full_text=False  # Only return generated text
            )
            
            # Extract generated text
            response = outputs[0]['generated_text'].strip()
            
            # Clean up response (remove any remaining prompt)
            if prompt in response:
                response = response.replace(prompt, "").strip()
            
            return response
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I apologize, but I encountered an error generating a response."
    
    def generate_stream(self, 
                       prompt: str,
                       max_new_tokens: int = None,
                       temperature: float = None) -> Iterator[str]:
        """
        Generate streaming response.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum new tokens to generate
            temperature: Sampling temperature
            
        Yields:
            Generated text tokens
        """
        max_new_tokens = max_new_tokens or self.max_tokens
        temperature = temperature or self.temperature
        
        try:
            # Encode input
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")
            inputs = inputs.to(self.device)
            
            # Generate with streaming
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    outputs = self.model(inputs)
                    logits = outputs.logits[0, -1, :]
                    
                    # Apply temperature
                    if temperature > 0:
                        logits = logits / temperature
                    
                    # Sample next token
                    probs = torch.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, 1)
                    
                    # Decode and yield
                    token_text = self.tokenizer.decode(next_token, skip_special_tokens=True)
                    yield token_text
                    
                    # Add to inputs for next iteration
                    inputs = torch.cat([inputs, next_token.unsqueeze(0)], dim=1)
                    
                    # Stop if EOS token
                    if next_token.item() == self.tokenizer.eos_token_id:
                        break
                        
        except Exception as e:
            logger.error(f"Error in streaming generation: {e}")
            yield "Error generating response."
    
    def answer_question(self, 
                       question: str,
                       context: str = "",
                       chat_history: str = "",
                       prompt_template: str = "basic_rag") -> str:
        """
        Answer a question using the specified prompt template.
        
        Args:
            question: User's question
            context: Retrieved context
            chat_history: Previous conversation history
            prompt_template: Prompt template to use
            
        Returns:
            Generated answer
        """
        # Select prompt template
        if prompt_template == "basic_rag":
            prompt = PromptTemplates.basic_rag_prompt(context, question)
        elif prompt_template == "conversational_rag":
            prompt = PromptTemplates.conversational_rag_prompt(context, chat_history, question)
        elif prompt_template == "summary":
            prompt = PromptTemplates.summary_prompt(context)
        else:
            # Default to basic RAG
            prompt = PromptTemplates.basic_rag_prompt(context, question)
        
        return self.generate(prompt)
    
    def summarize_document(self, text: str, max_length: int = 200) -> str:
        """
        Summarize a document.
        
        Args:
            text: Document text to summarize
            max_length: Maximum length of summary
            
        Returns:
            Document summary
        """
        prompt = PromptTemplates.summary_prompt(text)
        return self.generate(prompt, max_new_tokens=max_length)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'max_tokens': self.max_tokens,
            'temperature': self.temperature,
            'use_8bit': self.use_8bit,
            'vocab_size': len(self.tokenizer) if self.tokenizer else None
        }


class SimpleLLMGenerator:
    """Simple LLM generator using basic models for faster loading."""
    
    def __init__(self):
        """Initialize with a simple, fast model."""
        self.responses = {
            "greeting": "Hello! I'm here to help you with questions about your documents.",
            "default": "I understand your question, but I need more context from your documents to provide a specific answer.",
            "no_context": "I don't have enough information in the provided documents to answer this question.",
        }
    
    def generate(self, prompt: str) -> str:
        """Generate a simple response."""
        if "hello" in prompt.lower() or "hi" in prompt.lower():
            return self.responses["greeting"]
        elif not prompt.strip():
            return self.responses["default"]
        else:
            return f"Based on the provided context, here's what I can tell you: {self.responses['default']}"
    
    def answer_question(self, question: str, context: str = "", **kwargs) -> str:
        """Answer a question with simple logic."""
        if not context.strip():
            return self.responses["no_context"]
        
        # Simple keyword matching for demonstration
        question_lower = question.lower()
        context_lower = context.lower()
        
        common_words = set(question_lower.split()) & set(context_lower.split())
        
        if common_words:
            return f"Based on the documents, I can see information related to your question about {', '.join(list(common_words)[:3])}. {context[:200]}..."
        else:
            return self.responses["default"]


def create_llm_generator(model_name: str = None, 
                        use_simple: bool = False,
                        **kwargs) -> LLMGenerator:
    """
    Factory function to create an LLM generator.
    
    Args:
        model_name: Model name to use
        use_simple: Whether to use simple fallback generator
        **kwargs: Additional arguments for LLMGenerator
        
    Returns:
        LLMGenerator instance
    """
    if use_simple:
        return SimpleLLMGenerator()
    
    try:
        return LLMGenerator(model_name=model_name, **kwargs)
    except Exception as e:
        logger.warning(f"Failed to load full LLM, falling back to simple generator: {e}")
        return SimpleLLMGenerator()