import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import json
from pathlib import Path
from typing import List, Dict, Any
import pickle
import torch

class EmbeddingManager:
    """Gère les embeddings et le stockage vectoriel"""
    
    def __init__(self, config):
        self.config = config
        self.model = None
        self.index = None
        self.chunks = []
        self.metadata = []
        
    def initialize_model(self):
        """Initialise le modèle d'embedding"""
        print("Chargement du modèle d'embedding...")
        self.model = SentenceTransformer(self.config.EMBEDDING_MODEL)
        print("Modèle d'embedding chargé!")
    
    def create_embeddings(self, chunks: List[Dict]) -> np.ndarray:
        """
        Crée les embeddings pour tous les chunks
        """
        if not self.model:
            self.initialize_model()
        
        texts = [chunk["text"] for chunk in chunks]
        
        print(f"Création des embeddings pour {len(texts)} chunks...")
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        self.chunks = chunks
        self.metadata = [{
            "chunk_id": chunk["chunk_id"],
            "estimated_page": chunk["estimated_page"],
            "file_hash": chunk["file_hash"],
            "total_pages": chunk["total_pages"]
        } for chunk in chunks]
        
        return embeddings
    
    def create_faiss_index(self, embeddings: np.ndarray):
        """
        Crée un index FAISS pour la recherche vectorielle
        """
        dimension = embeddings.shape[1]
        
        # Créer un index FlatIP (Inner Product) pour similarité cosinus
        # Normaliser les embeddings pour la similarité cosinus
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)
    
    def save_vector_store(self, file_name: str):
        """
        Sauvegarde l'index FAISS et les métadonnées
        """
        base_name = Path(file_name).stem
        index_path = Path(self.config.VECTOR_STORE_DIR) / f"{base_name}_index.faiss"
        metadata_path = Path(self.config.VECTOR_STORE_DIR) / f"{base_name}_metadata.pkl"

        # Crée le dossier VECTOR_STORE_DIR s'il n'existe pas
        index_path.parent.mkdir(parents=True, exist_ok=True)

        # Sauvegarder l'index FAISS
        faiss.write_index(self.index, str(index_path))

        # Sauvegarder les métadonnées
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                "chunks": self.chunks,
                "metadata": self.metadata,
                "config": {
                    "model": self.config.EMBEDDING_MODEL,
                    "dimension": self.index.d if self.index else None
                }
            }, f)

        return str(index_path), str(metadata_path)
    
    def load_vector_store(self, index_path: str, metadata_path: str):
        """
        Charge un index FAISS et ses métadonnées
        """
        # Charger l'index FAISS
        self.index = faiss.read_index(index_path)
        
        # Charger les métadonnées
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
            self.chunks = data["chunks"]
            self.metadata = data["metadata"]
        
        # Initialiser le modèle si nécessaire
        if not self.model:
            self.initialize_model()
    
    def search_similar(self, query: str, k: int = 5) -> List[Dict]:
        """
        Recherche les chunks les plus similaires à la requête
        """
        if not self.model or not self.index:
            raise ValueError("Modèle ou index non initialisé")
        
        # Embedding de la requête
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        
        # Recherche dans l'index
        distances, indices = self.index.search(query_embedding, min(k, len(self.chunks)))
        
        # Préparer les résultats
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx != -1:  # -1 signifie pas de résultat
                chunk = self.chunks[idx]
                metadata = self.metadata[idx]
                
                results.append({
                    "score": float(distance),
                    "text": chunk["text"],
                    "chunk_id": chunk["chunk_id"],
                    "estimated_page": chunk["estimated_page"],
                    "file_hash": chunk["file_hash"],
                    "total_pages": chunk["total_pages"],
                    "position": f"Page ~{chunk['estimated_page']}/{chunk['total_pages']}"
                })
        
        return results
