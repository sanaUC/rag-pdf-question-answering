"""
Package RAG PDF - Système de question-réponse sur documents
"""

__version__ = "1.0.0"
__author__ = "RAG PDF Team"

# Import des modules principaux
from .document_processor import DocumentProcessor
from .embeddings import EmbeddingManager
from .retriever import HybridRetriever
from .generator import ResponseGenerator

__all__ = [
    "DocumentProcessor",
    "EmbeddingManager", 
    "HybridRetriever",
    "ResponseGenerator"
]