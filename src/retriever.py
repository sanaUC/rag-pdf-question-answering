from typing import List, Dict
import numpy as np
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize

class HybridRetriever:
    """
    Combine la recherche vectorielle (embeddings)
    et la recherche lexicale (BM25)
    """

    def __init__(self, embedding_manager):
        # Gestionnaire des embeddings (FAISS, Chroma, etc.)
        self.embedding_manager = embedding_manager

        # Index BM25
        self.bm25_index = None

        # Chunks tokenisés pour BM25
        self.tokenized_chunks = None

        # Mapping sécurisé : chunk_id -> index BM25
        self.chunk_id_to_bm25_index = {}

    def build_bm25_index(self, chunks: List[Dict]):
        """
        Construit l'index BM25 à partir des chunks textuels
        """
        # Tokenisation des textes pour BM25
        self.tokenized_chunks = []
        self.chunk_id_to_bm25_index = {}

        for idx, chunk in enumerate(chunks):
            self.tokenized_chunks.append(self._tokenize_text(chunk["text"]))

            # Sauvegarde du mapping pour éviter les erreurs d’index
            self.chunk_id_to_bm25_index[chunk["chunk_id"]] = idx

        # Création de l'index BM25
        self.bm25_index = BM25Okapi(self.tokenized_chunks)

    def _tokenize_text(self, text: str) -> List[str]:
        """
        Tokenisation simple et stable pour BM25
        (sans suppression agressive pour éviter les problèmes)
        """
        return word_tokenize(text.lower())

    def retrieve(self, query: str, k: int = 5, alpha: float = 0.7) -> List[Dict]:
        """
        Recherche hybride :
        - recherche vectorielle (sémantique)
        - recherche BM25 (lexicale)
        - combinaison des scores
        """

        # 1️⃣ Recherche vectorielle (on récupère plus de résultats pour la fusion)
        vector_results = self.embedding_manager.search_similar(query, k * 2)

        # 2️⃣ Recherche BM25 si l'index existe
        if self.bm25_index and self.tokenized_chunks:
            tokenized_query = self._tokenize_text(query)

            # Calcul des scores BM25
            bm25_scores = self.bm25_index.get_scores(tokenized_query)

            # Normalisation des scores BM25 (0 → 1)
            if np.max(bm25_scores) > 0:
                bm25_scores = bm25_scores / np.max(bm25_scores)

            combined_results = []

            for result in vector_results:
                chunk_id = result["chunk_id"]

                # Score vectoriel (déjà normalisé)
                vector_score = result["score"]

                # Récupération sécurisée du score BM25
                bm25_idx = self.chunk_id_to_bm25_index.get(chunk_id, None)
                bm25_score = bm25_scores[bm25_idx] if bm25_idx is not None else 0

                # Score combiné (hybride)
                combined_score = alpha * vector_score + (1 - alpha) * bm25_score

                # Résultat enrichi
                combined_result = result.copy()
                combined_result["combined_score"] = combined_score
                combined_result["vector_score"] = vector_score
                combined_result["bm25_score"] = bm25_score

                combined_results.append(combined_result)

            # Tri par score combiné décroissant
            combined_results.sort(
                key=lambda x: x["combined_score"],
                reverse=True
            )

            # Retourner les top-k résultats
            return combined_results[:k]

        # 3️⃣ Fallback : recherche vectorielle seule
        return vector_results[:k]

    def format_context(self, results: List[Dict]) -> str:
        """
        Formate le contexte à fournir au modèle génératif
        """
        context_parts = []

        for i, result in enumerate(results):
            context_parts.append(
                f"[Source {i+1} – Page estimée: {result.get('estimated_page', 'N/A')}]:\n"
                f"{result['text']}\n"
            )

        return "\n".join(context_parts)
