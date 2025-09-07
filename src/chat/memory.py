"""
Conversation memory management for maintaining chat context.
Handles storage and retrieval of conversation history.
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
import json
from pathlib import Path

from ..config import config

logger = logging.getLogger(__name__)

@dataclass
class ChatMessage:
    """Represents a single chat message."""
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: datetime
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ChatMessage':
        """Create from dictionary."""
        data = data.copy()
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)

@dataclass
class ConversationTurn:
    """Represents a complete conversation turn (question + answer)."""
    question: str
    answer: str
    context_used: List[str]
    sources: List[Dict[str, Any]]
    timestamp: datetime
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ConversationTurn':
        """Create from dictionary."""
        data = data.copy()
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)

class ConversationMemory:
    """Manages conversation memory and context."""
    
    def __init__(self, 
                 max_history_length: int = None,
                 context_window_size: int = None,
                 auto_save: bool = True,
                 save_path: Optional[Path] = None):
        """
        Initialize conversation memory.
        
        Args:
            max_history_length: Maximum number of turns to keep
            context_window_size: Maximum context size in tokens
            auto_save: Whether to auto-save conversations
            save_path: Path to save conversation history
        """
        self.max_history_length = max_history_length or config.chat.max_history_length
        self.context_window_size = context_window_size or config.chat.context_window_size
        self.auto_save = auto_save
        self.save_path = save_path or Path("./data/conversations")
        
        # Initialize storage
        self.messages: List[ChatMessage] = []
        self.turns: List[ConversationTurn] = []
        self.session_id: Optional[str] = None
        
        # Ensure save directory exists
        if self.auto_save:
            self.save_path.mkdir(parents=True, exist_ok=True)
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Add a message to the conversation.
        
        Args:
            role: 'user' or 'assistant'
            content: Message content
            metadata: Optional metadata
        """
        message = ChatMessage(
            role=role,
            content=content,
            timestamp=datetime.now(),
            metadata=metadata
        )
        
        self.messages.append(message)
        
        # Trim if exceeding max length
        if len(self.messages) > self.max_history_length * 2:  # *2 for user+assistant pairs
            self.messages = self.messages[-(self.max_history_length * 2):]
        
        if self.auto_save:
            self._save_conversation()
    
    def add_turn(self, 
                question: str,
                answer: str,
                context_used: List[str] = None,
                sources: List[Dict[str, Any]] = None,
                metadata: Optional[Dict[str, Any]] = None):
        """
        Add a complete conversation turn.
        
        Args:
            question: User's question
            answer: Assistant's answer
            context_used: Context chunks used for the answer
            sources: Source documents used
            metadata: Optional metadata
        """
        turn = ConversationTurn(
            question=question,
            answer=answer,
            context_used=context_used or [],
            sources=sources or [],
            timestamp=datetime.now(),
            metadata=metadata
        )
        
        self.turns.append(turn)
        
        # Also add as messages
        self.add_message("user", question, metadata)
        self.add_message("assistant", answer, metadata)
        
        # Trim turns if exceeding max length
        if len(self.turns) > self.max_history_length:
            self.turns = self.turns[-self.max_history_length:]
    
    def get_recent_messages(self, count: int = None) -> List[ChatMessage]:
        """
        Get recent messages.
        
        Args:
            count: Number of recent messages to get
            
        Returns:
            List of recent messages
        """
        count = count or self.max_history_length * 2
        return self.messages[-count:] if self.messages else []
    
    def get_recent_turns(self, count: int = None) -> List[ConversationTurn]:
        """
        Get recent conversation turns.
        
        Args:
            count: Number of recent turns to get
            
        Returns:
            List of recent turns
        """
        count = count or self.max_history_length
        return self.turns[-count:] if self.turns else []
    
    def get_conversation_context(self, include_sources: bool = False) -> str:
        """
        Get conversation context as formatted string.
        
        Args:
            include_sources: Whether to include source information
            
        Returns:
            Formatted conversation context
        """
        if not self.turns:
            return ""
        
        context_parts = []
        recent_turns = self.get_recent_turns(5)  # Last 5 turns
        
        for turn in recent_turns:
            context_parts.append(f"Human: {turn.question}")
            context_parts.append(f"Assistant: {turn.answer}")
            
            if include_sources and turn.sources:
                source_info = ", ".join([s.get('source_file', 'Unknown') for s in turn.sources[:3]])
                context_parts.append(f"[Sources: {source_info}]")
            
            context_parts.append("")  # Empty line between turns
        
        return "\n".join(context_parts)
    
    def get_context_for_llm(self, max_tokens: int = None) -> str:
        """
        Get context formatted for LLM consumption.
        
        Args:
            max_tokens: Maximum tokens to include
            
        Returns:
            LLM-formatted context
        """
        max_tokens = max_tokens or self.context_window_size
        
        if not self.messages:
            return ""
        
        context_parts = []
        current_tokens = 0
        
        # Go through messages in reverse order
        for message in reversed(self.messages):
            # Estimate tokens (rough approximation)
            message_tokens = len(message.content.split()) * 1.3
            
            if current_tokens + message_tokens <= max_tokens:
                role_prefix = "Human" if message.role == "user" else "Assistant"
                context_parts.insert(0, f"{role_prefix}: {message.content}")
                current_tokens += message_tokens
            else:
                break
        
        return "\n".join(context_parts)
    
    def search_history(self, query: str, max_results: int = 5) -> List[ConversationTurn]:
        """
        Search conversation history for relevant turns.
        
        Args:
            query: Search query
            max_results: Maximum results to return
            
        Returns:
            List of relevant conversation turns
        """
        if not self.turns:
            return []
        
        query_lower = query.lower()
        scored_turns = []
        
        for turn in self.turns:
            score = 0
            
            # Check question
            if query_lower in turn.question.lower():
                score += 2
            
            # Check answer
            if query_lower in turn.answer.lower():
                score += 1
            
            # Check context
            for context in turn.context_used:
                if query_lower in context.lower():
                    score += 0.5
            
            if score > 0:
                scored_turns.append((score, turn))
        
        # Sort by score and return top results
        scored_turns.sort(key=lambda x: x[0], reverse=True)
        return [turn for _, turn in scored_turns[:max_results]]
    
    def clear_history(self):
        """Clear conversation history."""
        self.messages.clear()
        self.turns.clear()
        logger.info("Conversation history cleared")
    
    def set_session_id(self, session_id: str):
        """Set the session ID for this conversation."""
        self.session_id = session_id
    
    def _save_conversation(self):
        """Save conversation to file."""
        if not self.session_id:
            return
        
        try:
            save_file = self.save_path / f"{self.session_id}.json"
            
            conversation_data = {
                'session_id': self.session_id,
                'messages': [msg.to_dict() for msg in self.messages],
                'turns': [turn.to_dict() for turn in self.turns],
                'last_updated': datetime.now().isoformat()
            }
            
            with open(save_file, 'w', encoding='utf-8') as f:
                json.dump(conversation_data, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            logger.error(f"Error saving conversation: {e}")
    
    def load_conversation(self, session_id: str) -> bool:
        """
        Load conversation from file.
        
        Args:
            session_id: Session ID to load
            
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            save_file = self.save_path / f"{session_id}.json"
            
            if not save_file.exists():
                return False
            
            with open(save_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.session_id = data['session_id']
            self.messages = [ChatMessage.from_dict(msg) for msg in data.get('messages', [])]
            self.turns = [ConversationTurn.from_dict(turn) for turn in data.get('turns', [])]
            
            logger.info(f"Loaded conversation {session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading conversation {session_id}: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get conversation statistics."""
        if not self.turns:
            return {'total_turns': 0, 'total_messages': 0}
        
        total_questions = len([t for t in self.turns])
        total_context_used = sum(len(t.context_used) for t in self.turns)
        avg_context_per_turn = total_context_used / total_questions if total_questions > 0 else 0
        
        return {
            'total_turns': len(self.turns),
            'total_messages': len(self.messages),
            'avg_context_per_turn': avg_context_per_turn,
            'session_id': self.session_id,
            'oldest_turn': self.turns[0].timestamp.isoformat() if self.turns else None,
            'newest_turn': self.turns[-1].timestamp.isoformat() if self.turns else None
        }


def create_conversation_memory(session_id: str = None, **kwargs) -> ConversationMemory:
    """
    Factory function to create conversation memory.
    
    Args:
        session_id: Optional session ID
        **kwargs: Additional arguments for ConversationMemory
        
    Returns:
        ConversationMemory instance
    """
    memory = ConversationMemory(**kwargs)
    if session_id:
        memory.set_session_id(session_id)
        memory.load_conversation(session_id)
    return memory