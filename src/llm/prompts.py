"""
Prompt templates for RAG system.
Contains various prompt templates for different use cases.
"""

from typing import List, Dict, Any

class PromptTemplates:
    """Collection of prompt templates for RAG interactions."""
    
    @staticmethod
    def basic_rag_prompt(context: str, question: str) -> str:
        """
        Basic RAG prompt template.
        
        Args:
            context: Retrieved context from documents
            question: User's question
            
        Returns:
            Formatted prompt
        """
        return f"""Based on the following context, please answer the question. If the answer cannot be found in the context, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:"""
    
    @staticmethod
    def conversational_rag_prompt(context: str, 
                                chat_history: str, 
                                question: str) -> str:
        """
        Conversational RAG prompt template.
        
        Args:
            context: Retrieved context from documents
            chat_history: Previous conversation history
            question: Current user question
            
        Returns:
            Formatted prompt
        """
        return f"""You are a helpful AI assistant that answers questions based on the provided context and conversation history. Please provide accurate, helpful answers based on the information given.

Context from documents:
{context}

Previous conversation:
{chat_history}

Current question: {question}

Instructions:
- Use the context and conversation history to provide relevant answers
- If the answer isn't in the context, say "I don't have enough information about that in the provided documents"
- Be conversational and helpful
- Reference specific parts of the documents when possible

Answer:"""
    
    @staticmethod
    def summary_prompt(text: str) -> str:
        """
        Prompt for summarizing documents.
        
        Args:
            text: Text to summarize
            
        Returns:
            Formatted prompt
        """
        return f"""Please provide a concise summary of the following text. Focus on the main points and key information.

Text to summarize:
{text}

Summary:"""
    
    @staticmethod
    def citation_rag_prompt(context_with_sources: List[Dict[str, Any]], 
                           question: str) -> str:
        """
        RAG prompt template that includes source citations.
        
        Args:
            context_with_sources: List of context chunks with source information
            question: User's question
            
        Returns:
            Formatted prompt
        """
        # Format context with source numbers
        formatted_context = ""
        for i, chunk in enumerate(context_with_sources, 1):
            source_info = f"[{i}] From {chunk.get('source_file', 'Unknown')}"
            if 'page_number' in chunk.get('metadata', {}):
                source_info += f", Page {chunk['metadata']['page_number']}"
            
            formatted_context += f"{source_info}:\n{chunk['document']}\n\n"
        
        return f"""Answer the following question based on the provided context. Include source citations in your answer using the format [1], [2], etc.

Context:
{formatted_context}

Question: {question}

Please provide a detailed answer with proper citations to the source materials.

Answer:"""
    
    @staticmethod
    def multi_turn_prompt(context: str, 
                         conversation_history: List[Dict[str, str]], 
                         current_question: str) -> str:
        """
        Multi-turn conversation prompt template.
        
        Args:
            context: Retrieved context
            conversation_history: List of previous Q&A pairs
            current_question: Current user question
            
        Returns:
            Formatted prompt
        """
        # Format conversation history
        history_text = ""
        for turn in conversation_history[-5:]:  # Keep last 5 turns
            history_text += f"Human: {turn['question']}\nAssistant: {turn['answer']}\n\n"
        
        return f"""You are having a conversation with a user about documents. Use the context and conversation history to answer the current question.

Relevant context:
{context}

Conversation history:
{history_text}

Current question: {current_question}

Please provide a helpful answer that takes into account both the context and the conversation flow.

Answer:"""
    
    @staticmethod
    def clarification_prompt(question: str, context: str) -> str:
        """
        Prompt for when clarification is needed.
        
        Args:
            question: User's question
            context: Available context
            
        Returns:
            Formatted prompt
        """
        return f"""The user asked a question, but it may be unclear or need clarification. Based on the available context, either answer the question if possible, or ask for clarification.

Available context:
{context}

User's question: {question}

If the question is clear and answerable with the context, provide the answer. If the question is ambiguous or needs more information, ask for clarification.

Response:"""
    
    @staticmethod
    def custom_prompt(template: str, **kwargs) -> str:
        """
        Custom prompt template with variable substitution.
        
        Args:
            template: Template string with {variable} placeholders
            **kwargs: Variables to substitute
            
        Returns:
            Formatted prompt
        """
        try:
            return template.format(**kwargs)
        except KeyError as e:
            raise ValueError(f"Missing required variable in prompt template: {e}")
    
    @staticmethod
    def get_available_templates() -> Dict[str, str]:
        """Get list of available prompt templates."""
        return {
            'basic_rag': 'Basic RAG prompt for simple Q&A',
            'conversational_rag': 'Conversational RAG with chat history',
            'summary': 'Document summarization prompt',
            'citation_rag': 'RAG with source citations',
            'multi_turn': 'Multi-turn conversation prompt',
            'clarification': 'Prompt for handling unclear questions',
            'custom': 'Custom template with variable substitution'
        }