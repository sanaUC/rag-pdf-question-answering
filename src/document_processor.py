import os
import PyPDF2
import pdfplumber
from typing import List, Dict, Any, Tuple
import hashlib
import json
from pathlib import Path
import nltk
from nltk.tokenize import sent_tokenize
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentProcessor:
    """Classe pour traiter les documents PDF"""
    
    def __init__(self, config):
        self.config = config
        
    def extract_text_from_pdf(self, file_path: str) -> Tuple[str, Dict]:
        """
        Extrait le texte d'un PDF avec métadonnées
        """
        text = ""
        metadata = {
            "pages": [],
            "total_pages": 0,
            "file_hash": self._calculate_file_hash(file_path)
        }
        
        try:
            # Extraction avec pdfplumber (plus précis)
            with pdfplumber.open(file_path) as pdf:
                metadata["total_pages"] = len(pdf.pages)
                
                for page_num, page in enumerate(pdf.pages, 1):
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n\n"
                        metadata["pages"].append({
                            "page": page_num,
                            "char_count": len(page_text),
                            "word_count": len(page_text.split())
                        })
                    
                    # Extraction des tables si présentes
                    tables = page.extract_tables()
                    if tables:
                        for table in tables:
                            # Convertir la table en texte
                            table_text = self._table_to_text(table)
                            text += table_text + "\n\n"
            
            # Vérifier si pdfplumber a bien extrait le texte
            if not text.strip():
                # Fallback à PyPDF2
                print("Fallback à PyPDF2...")
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    metadata["total_pages"] = len(pdf_reader.pages)
                    
                    for page_num in range(len(pdf_reader.pages)):
                        page = pdf_reader.pages[page_num]
                        page_text = page.extract_text()
                        text += page_text + "\n\n"
                        
                        metadata["pages"].append({
                            "page": page_num + 1,
                            "char_count": len(page_text),
                            "word_count": len(page_text.split())
                        })
        
        except Exception as e:
            print(f"Erreur lors de l'extraction: {e}")
            raise
        
        return text.strip(), metadata
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calcule le hash MD5 d'un fichier"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def _table_to_text(self, table: List[List]) -> str:
        """Convertit une table en texte lisible"""
        table_text = ""
        for row in table:
            row_text = " | ".join([str(cell) if cell is not None else "" for cell in row])
            table_text += row_text + "\n"
        return table_text
    
    def chunk_text(self, text: str, metadata: Dict) -> List[Dict]:
        """
        Découpe le texte en chunks avec préservation des métadonnées
        """
        # Initialiser le splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.CHUNK_SIZE,
            chunk_overlap=self.config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        # Créer des chunks
        chunks = text_splitter.split_text(text)
        
        # Ajouter les métadonnées à chaque chunk
        chunks_with_metadata = []
        
        # Estimer la page pour chaque chunk (approximation)
        total_chars = sum([len(chunk) for chunk in chunks])
        cumulative_chars = 0
        
        for i, chunk in enumerate(chunks):
            # Estimer la page de début
            progress = cumulative_chars / total_chars if total_chars > 0 else 0
            estimated_page = int(progress * metadata["total_pages"]) + 1
            estimated_page = min(estimated_page, metadata["total_pages"])
            
            chunk_metadata = {
                "chunk_id": i,
                "text": chunk,
                "estimated_page": estimated_page,
                "char_count": len(chunk),
                "word_count": len(chunk.split()),
                "file_hash": metadata["file_hash"],
                "total_pages": metadata["total_pages"]
            }
            
            chunks_with_metadata.append(chunk_metadata)
            cumulative_chars += len(chunk)
        
        return chunks_with_metadata
    
    def save_chunks(self, chunks: List[Dict], file_name: str):
        """
        Sauvegarde les chunks dans un fichier JSON
        """
        output_path = Path(self.config.PROCESSED_DIR) / f"{Path(file_name).stem}_chunks.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        
        return str(output_path)