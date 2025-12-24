import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from typing import Dict
import logging

logging.basicConfig(level=logging.INFO)

class ResponseGenerator:
    """Génère des réponses basées sur le contexte récupéré"""
    
    def __init__(self, config):
        self.config = config
        self.tokenizer = None
        self.model = None
        self.generator = None
        
    def initialize_model(self):
        """Initialise le modèle de génération"""
        if self.generator:
            return

        logging.info("Chargement du modèle de génération...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.LANGUAGE_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.config.LANGUAGE_MODEL)
        device = 0 if torch.cuda.is_available() else -1
        self.generator = pipeline(
            "text2text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=device
        )
        logging.info("Modèle de génération chargé!")
    
    def generate_response(self, query: str, context: str, max_new_tokens: int = 200) -> Dict:
        """Génère une réponse basée sur la requête et le contexte"""
        if not self.generator:
            self.initialize_model()
        
        prompt = self._create_prompt(query, context)
        
        try:
            results = self.generator(
                prompt,
                max_new_tokens=max_new_tokens,
                min_length=30,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.5,
                num_return_sequences=1
            )
            
            generated_text = results[0]['generated_text']
            cleaned_response = self._clean_response(generated_text)
            
            return {
                "response": cleaned_response,
                "full_prompt": prompt,
                "generated_text": generated_text
            }
            
        except Exception as e:
            logging.error(f"Erreur lors de la génération: {type(e).__name__} - {e}")
            return {
                "response": f"Basé sur le document, je trouve que: {context[:200]}...",
                "error": f"{type(e).__name__}: {e}"
            }
    
    def _create_prompt(self, query: str, context: str) -> str:
        """Crée un prompt structuré et tronqué pour éviter les répétitions"""
        # Limiter le contexte à 2000 caractères pour éviter la répétition excessive
        context = context[:2000]
        prompt = f"""Basé sur le contexte suivant du document, réponds à la question. 
Si l'information n'est pas dans le contexte, dis que tu ne sais pas.
Cite les numéros de page approximatifs lorsque possible.

CONTEXTE DU DOCUMENT:
{context}

QUESTION: {query}

RÉPONSE DÉTAILLÉE:"""
        return prompt
    
    def _clean_response(self, response: str) -> str:
        """Nettoie, supprime répétitions et lignes inutiles"""
        lines = response.split('\n')
        seen = set()
        cleaned_lines = []

        for line in lines:
            # ignorer lignes inutiles
            if any(k in line.lower() for k in ['contexte', 'question', 'prompt']):
                continue
            # ignorer lignes en anglais ou doublons exacts
            if line.strip() in seen or any(c.isalpha() and c in line for c in "abcdefghijklmnopqrstuvwxyz") and not line.strip().isascii():
                continue
            seen.add(line.strip())
            cleaned_lines.append(line.strip())
        
        cleaned_response = '\n'.join(cleaned_lines).strip()
        
        # ajouter mention de source si absente
        if "page" not in cleaned_response.lower() and "source" not in cleaned_response.lower():
            cleaned_response += "\n\n(Information extraite du document fourni)"
        
        return cleaned_response
