#!/usr/bin/env python3
"""
Script pour télécharger les modèles nécessaires
"""

import os
import sys
from pathlib import Path

# Ajouter le répertoire parent au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from sentence_transformers import SentenceTransformer
import nltk

def download_all_models():
    """Télécharge tous les modèles nécessaires"""
    
    print("Téléchargement des modèles...")
    
    # Télécharger les données NLTK
    print("Téléchargement des données NLTK...")
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')
    
    # Modèle d'embedding
    print("Téléchargement du modèle d'embedding...")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # Modèle de génération
    print("Téléchargement du modèle de génération...")
    #tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    #model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    
    # Alternative: modèle plus léger si nécessaire
    print("Téléchargement du modèle de génération...")
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

    print("Tous les modèles ont été téléchargés avec succès!")

if __name__ == "__main__":
    download_all_models()