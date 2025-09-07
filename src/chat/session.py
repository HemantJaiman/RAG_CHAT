"""
Session management for handling multiple conversation sessions.
Supports user sessions, persistence, and session-specific data.
"""

import logging
import uuid
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path
import json

from .memory import ConversationMemory

logger = logging.getLogger(__name__)

class SessionManager:
    """Manages multiple conversation sessions."""
    
    def __init__(self, 
                 sessions_dir: Path = None,
                 max_sessions: int = 100):
        """
        Initialize session manager.
        
        Args:
            sessions_dir: Directory to store session data
            max_sessions: Maximum number of sessions to keep
        """
        self.sessions_dir = sessions_dir or Path("./data/sessions")
        self.max_sessions = max_sessions
        
        # Active sessions in memory
        self.active_sessions: Dict[str, ConversationMemory] = {}
        
        # Session metadata
        self.session_metadata: Dict[str, Dict[str, Any]] = {}
        
        # Ensure directory exists
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        
        # Load session metadata
        self._load_session_metadata()
    
    def create_session(self, user_id: str = None) -> str:
        """
        Create a new conversation session.
        
        Args:
            user_id: Optional user identifier
            
        Returns:
            Session ID
        """
        session_id = str(uuid.uuid4())
        
        # Create conversation memory for this session
        memory = ConversationMemory(
            auto_save=True,
            save_path=self.sessions_dir / "conversations"
        )
        memory.set_session_id(session_id)
        
        # Store in active sessions
        self.active_sessions[session_id] = memory
        
        # Store metadata
        self.session_metadata[session_id] = {
            'created_at': datetime.now().isoformat(),
            'user_id': user_id,
            'last_activity': datetime.now().isoformat(),
            'message_count': 0,
            'turn_count': 0
        }
        
        # Clean up old sessions if we have too many
        self._cleanup_old_sessions()
        
        # Save metadata
        self._save_session_metadata()
        
        logger.info(f"Created new session: {session_id}")
        return session_id
    
    def get_session(self, session_id: str) -> Optional[ConversationMemory]:
        """
        Get conversation memory for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            ConversationMemory instance or None if not found
        """
        # Check if already in active sessions
        if session_id in self.active_sessions:
            self._update_session_activity(session_id)
            return self.active_sessions[session_id]
        
        # Try to load from disk
        if session_id in self.session_metadata:
            memory = ConversationMemory(
                auto_save=True,
                save_path=self.sessions_dir / "conversations"
            )
            
            if memory.load_conversation(session_id):
                self.active_sessions[session_id] = memory
                self._update_session_activity(session_id)
                return memory
        
        return None
    
    def list_sessions(self, user_id: str = None) -> List[Dict[str, Any]]:
        """
        List all sessions, optionally filtered by user.
        
        Args:
            user_id: Optional user ID filter
            
        Returns:
            List of session information
        """
        sessions = []
        
        for session_id, metadata in self.session_metadata.items():
            if user_id is None or metadata.get('user_id') == user_id:
                # Get additional info if session is active
                session_info = metadata.copy()
                session_info['session_id'] = session_id
                
                if session_id in self.active_sessions:
                    memory = self.active_sessions[session_id]
                    stats = memory.get_statistics()
                    session_info.update(stats)
                
                sessions.append(session_info)
        
        # Sort by last activity
        sessions.sort(key=lambda x: x.get('last_activity', ''), reverse=True)
        return sessions
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session and its data.
        
        Args:
            session_id: Session to delete
            
        Returns:
            True if deleted successfully
        """
        try:
            # Remove from active sessions
            if session_id in self.active_sessions:
                del self.active_sessions[session_id]
            
            # Remove metadata
            if session_id in self.session_metadata:
                del self.session_metadata[session_id]
            
            # Delete conversation file
            conv_file = self.sessions_dir / "conversations" / f"{session_id}.json"
            if conv_file.exists():
                conv_file.unlink()
            
            self._save_session_metadata()
            
            logger.info(f"Deleted session: {session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting session {session_id}: {e}")
            return False
    
    def cleanup_inactive_sessions(self, hours: int = 24):
        """
        Clean up sessions inactive for specified hours.
        
        Args:
            hours: Hours of inactivity before cleanup
        """
        cutoff_time = datetime.now().timestamp() - (hours * 3600)
        
        sessions_to_remove = []
        for session_id, metadata in self.session_metadata.items():
            last_activity = datetime.fromisoformat(metadata['last_activity'])
            if last_activity.timestamp() < cutoff_time:
                sessions_to_remove.append(session_id)
        
        for session_id in sessions_to_remove:
            self.delete_session(session_id)
        
        if sessions_to_remove:
            logger.info(f"Cleaned up {len(sessions_to_remove)} inactive sessions")
    
    def get_session_stats(self) -> Dict[str, Any]:
        """Get overall session statistics."""
        total_sessions = len(self.session_metadata)
        active_sessions = len(self.active_sessions)
        
        # Calculate total messages/turns across all sessions
        total_messages = 0
        total_turns = 0
        
        for memory in self.active_sessions.values():
            stats = memory.get_statistics()
            total_messages += stats.get('total_messages', 0)
            total_turns += stats.get('total_turns', 0)
        
        return {
            'total_sessions': total_sessions,
            'active_sessions': active_sessions,
            'total_messages': total_messages,
            'total_turns': total_turns,
            'sessions_dir': str(self.sessions_dir)
        }
    
    def _update_session_activity(self, session_id: str):
        """Update last activity time for a session."""
        if session_id in self.session_metadata:
            self.session_metadata[session_id]['last_activity'] = datetime.now().isoformat()
            
            # Update counts if session is active
            if session_id in self.active_sessions:
                memory = self.active_sessions[session_id]
                stats = memory.get_statistics()
                self.session_metadata[session_id]['message_count'] = stats.get('total_messages', 0)
                self.session_metadata[session_id]['turn_count'] = stats.get('total_turns', 0)
            
            self._save_session_metadata()
    
    def _cleanup_old_sessions(self):
        """Remove oldest sessions if we exceed max_sessions."""
        if len(self.session_metadata) <= self.max_sessions:
            return
        
        # Sort sessions by last activity
        sorted_sessions = sorted(
            self.session_metadata.items(),
            key=lambda x: x[1].get('last_activity', ''),
            reverse=True
        )
        
        # Keep only the most recent sessions
        sessions_to_keep = dict(sorted_sessions[:self.max_sessions])
        sessions_to_remove = set(self.session_metadata.keys()) - set(sessions_to_keep.keys())
        
        for session_id in sessions_to_remove:
            self.delete_session(session_id)
    
    def _load_session_metadata(self):
        """Load session metadata from disk."""
        metadata_file = self.sessions_dir / "session_metadata.json"
        
        try:
            if metadata_file.exists():
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    self.session_metadata = json.load(f)
                logger.info(f"Loaded metadata for {len(self.session_metadata)} sessions")
        except Exception as e:
            logger.error(f"Error loading session metadata: {e}")
            self.session_metadata = {}
    
    def _save_session_metadata(self):
        """Save session metadata to disk."""
        metadata_file = self.sessions_dir / "session_metadata.json"
        
        try:
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.session_metadata, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error saving session metadata: {e}")


def create_session_manager(sessions_dir: Path = None) -> SessionManager:
    """
    Factory function to create a session manager.
    
    Args:
        sessions_dir: Directory for session storage
        
    Returns:
        SessionManager instance
    """
    return SessionManager(sessions_dir=sessions_dir)