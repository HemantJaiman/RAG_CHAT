"""
Retriever component for RAG Chat system.
Handles semantic search and document retrieval from the vector store.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from .vector_store import ChromaVectorStore, create_vector_store
from .vector_store import ChromaVectorStore, create_vector_store
from .embeddings import EmbeddingGenerator, create_embedding_generator

logger = logging.getLogger(__name__)

class DocumentRetriever:
    """Handles retrieval of relevant document chunks for queries."""
    
    def __init__(self, 
                 vector_store: ChromaVectorStore = None,
                 embedding_generator: EmbeddingGenerator = None,
                 default_k: int = 5,
                 score_threshold: float = 0.0):
        """
        Initialize the document retriever.
        
        Args:
            vector_store: ChromaDB vector store instance
            embedding_generator: Embedding generator instance
            default_k: Default number of documents to retrieve
            score_threshold: Minimum similarity score for results
        """
        self.vector_store = vector_store or create_vector_store()
        self.embedding_generator = embedding_generator or create_embedding_generator()
        self.default_k = default_k
        self.score_threshold = score_threshold
        
        logger.info("Document retriever initialized")
    
    def retrieve(self, 
                query: str, 
                k: int = None,
                filter_dict: Optional[Dict[str, Any]] = None,
                use_embedding: bool = True) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            filter_dict: Optional metadata filters
            use_embedding: Whether to use embeddings for search
            
        Returns:
            List of retrieved documents with metadata and scores
        """
        k = k or self.default_k
        
        try:
            if use_embedding:
                # Generate query embedding
                query_embedding = self.embedding_generator.encode_single(query)
                results = self.vector_store.similarity_search_with_embeddings(
                    query_embedding=query_embedding,
                    k=k,
                    filter_dict=filter_dict
                )
            else:
                # Use direct text search
                results = self.vector_store.similarity_search(
                    query=query,
                    k=k,
                    filter_dict=filter_dict
                )
            
            # Filter by score threshold and add relevance scores
            filtered_results = []
            for result in results:
                # Convert distance to similarity score (assuming cosine distance)
                similarity = 1 - result.get('distance', 1.0)
                
                if similarity >= self.score_threshold:
                    result['similarity_score'] = similarity
                    result['relevance_score'] = self._calculate_relevance_score(
                        query, result['document'], similarity
                    )
                    filtered_results.append(result)
            
            # Sort by relevance score
            filtered_results.sort(key=lambda x: x['relevance_score'], reverse=True)
            
            logger.info(f"Retrieved {len(filtered_results)} relevant documents for query")
            return filtered_results
            
        except Exception as e:
            logger.error(f"Error during retrieval: {e}")
            return []
    
    def retrieve_by_source(self, 
                          query: str,
                          source_file: str,
                          k: int = None) -> List[Dict[str, Any]]:
        """
        Retrieve documents from a specific source file.
        
        Args:
            query: Search query
            source_file: Source file to search within
            k: Number of documents to retrieve
            
        Returns:
            List of retrieved documents
        """
        filter_dict = {"source_file": source_file}
        return self.retrieve(query=query, k=k, filter_dict=filter_dict)
    
    def retrieve_multi_query(self, 
                           queries: List[str],
                           k: int = None,
                           merge_strategy: str = "union") -> List[Dict[str, Any]]:
        """
        Retrieve documents for multiple queries.
        
        Args:
            queries: List of search queries
            k: Number of documents to retrieve per query
            merge_strategy: How to merge results ("union", "intersection", "weighted")
            
        Returns:
            Merged list of retrieved documents
        """
        k = k or self.default_k
        all_results = []
        
        # Retrieve for each query
        for i, query in enumerate(queries):
            results = self.retrieve(query=query, k=k)
            
            # Add query information to results
            for result in results:
                result['query_index'] = i
                result['query_text'] = query
                all_results.append(result)
        
        # Merge results based on strategy
        if merge_strategy == "union":
            return self._merge_union(all_results)
        elif merge_strategy == "intersection":
            return self._merge_intersection(all_results)
        elif merge_strategy == "weighted":
            return self._merge_weighted(all_results)
        else:
            return all_results
    
    def get_context_for_query(self, 
                             query: str,
                             max_tokens: int = 4000,
                             k: int = None) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Get context text for a query, respecting token limits.
        
        Args:
            query: Search query
            max_tokens: Maximum tokens in context
            k: Number of documents to consider
            
        Returns:
            Tuple of (context_text, source_documents)
        """
        documents = self.retrieve(query=query, k=k)
        
        context_parts = []
        source_docs = []
        current_tokens = 0
        
        for doc in documents:
            # Estimate tokens (rough approximation)
            doc_tokens = len(doc['document'].split()) * 1.3
            
            if current_tokens + doc_tokens <= max_tokens:
                context_parts.append(doc['document'])
                source_docs.append(doc)
                current_tokens += doc_tokens
            else:
                break
        
        context_text = "\n\n".join(context_parts)
        return context_text, source_docs
    
    def _calculate_relevance_score(self, 
                                  query: str, 
                                  document: str, 
                                  similarity: float) -> float:
        """
        Calculate a relevance score combining similarity and other factors.
        
        Args:
            query: Original query
            document: Retrieved document
            similarity: Cosine similarity score
            
        Returns:
            Relevance score
        """
        # Start with similarity score
        score = similarity
        
        # Boost score if query terms appear in document
        query_terms = query.lower().split()
        document_lower = document.lower()
        
        term_matches = sum(1 for term in query_terms if term in document_lower)
        term_boost = term_matches / len(query_terms) if query_terms else 0
        
        # Combine similarity and term matching
        final_score = 0.7 * score + 0.3 * term_boost
        
        return min(final_score, 1.0)  # Cap at 1.0
    
    def _merge_union(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge results by taking union (removing duplicates)."""
        seen_ids = set()
        merged = []
        
        # Sort by relevance score first
        results.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        for result in results:
            if result['id'] not in seen_ids:
                seen_ids.add(result['id'])
                merged.append(result)
        
        return merged
    
    def _merge_intersection(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge results by taking intersection (common documents)."""
        if not results:
            return []
        
        # Group results by document ID
        id_groups = {}
        for result in results:
            doc_id = result['id']
            if doc_id not in id_groups:
                id_groups[doc_id] = []
            id_groups[doc_id].append(result)
        
        # Find IDs that appear in all queries
        query_indices = set(result['query_index'] for result in results)
        num_queries = len(query_indices)
        
        intersected = []
        for doc_id, group in id_groups.items():
            if len(set(r['query_index'] for r in group)) == num_queries:
                # This document appears in all queries
                # Take the one with highest relevance score
                best_result = max(group, key=lambda x: x['relevance_score'])
                intersected.append(best_result)
        
        return sorted(intersected, key=lambda x: x['relevance_score'], reverse=True)
    
    def _merge_weighted(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge results with weighted scoring."""
        # Group by document ID
        id_groups = {}
        for result in results:
            doc_id = result['id']
            if doc_id not in id_groups:
                id_groups[doc_id] = []
            id_groups[doc_id].append(result)
        
        # Calculate weighted scores
        weighted_results = []
        for doc_id, group in id_groups.items():
            # Average the relevance scores
            avg_score = sum(r['relevance_score'] for r in group) / len(group)
            
            # Use the result with highest individual score as base
            best_result = max(group, key=lambda x: x['relevance_score'])
            best_result['relevance_score'] = avg_score
            best_result['query_count'] = len(group)
            
            weighted_results.append(best_result)
        
        return sorted(weighted_results, key=lambda x: x['relevance_score'], reverse=True)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the retriever and vector store."""
        return {
            'vector_store_stats': self.vector_store.get_collection_stats(),
            'embedding_model_info': self.embedding_generator.get_model_info(),
            'default_k': self.default_k,
            'score_threshold': self.score_threshold
        }


def create_retriever(vector_store: ChromaVectorStore = None,
                    embedding_generator: EmbeddingGenerator = None) -> DocumentRetriever:
    """
    Factory function to create a document retriever.
    
    Args:
        vector_store: Vector store instance
        embedding_generator: Embedding generator instance
        
    Returns:
        DocumentRetriever instance
    """
    return DocumentRetriever(
        vector_store=vector_store,
        embedding_generator=embedding_generator
    )