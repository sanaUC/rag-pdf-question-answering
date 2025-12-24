import os
import sys
from pathlib import Path
import tempfile

# === CHANGEMENT CRITIQUE ===
# Utilisez un chemin court et simple pour éviter les problèmes Windows
# Chemin absolu garanti
if os.name == 'nt':  # Windows
    # Option 1: Chemin temporaire Windows
    VECTOR_STORE_DIR = Path(tempfile.gettempdir()) / "rag_vector_store"
    # Option 2: Chemin court dans Documents
    # VECTOR_STORE_DIR = Path("C:/Temp/rag_vector_store")
else:  # Linux/Mac
    VECTOR_STORE_DIR = Path.home() / ".rag_vector_store"

# Chemins du projet - Convertir en chemins absolus
BASE_DIR = Path(__file__).parent.absolute()
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"

# Création des répertoires avec vérification
for dir_path in [DATA_DIR, MODELS_DIR, UPLOAD_FOLDER, PROCESSED_DIR, VECTOR_STORE_DIR]:
    try:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Répertoire créé/vérifié: {dir_path}", file=sys.stderr)
    except Exception as e:
        print(f"✗ Erreur avec {dir_path}: {e}", file=sys.stderr)

# Configuration de l'application
class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-key-rag-pdf-2024'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max
    ALLOWED_EXTENSIONS = {'pdf'}
    
    # Modèles
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Modèle léger et performant
    LANGUAGE_MODEL = "google/flan-t5-small"  # Modèle plus léger pour tests
    
    # Paramètres RAG
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    TOP_K_RESULTS = 10
    SIMILARITY_THRESHOLD = 0.3
    
    # Chemins ABSOLUS
    UPLOAD_FOLDER = str(UPLOAD_FOLDER)
    PROCESSED_DIR = str(PROCESSED_DIR)
    VECTOR_STORE_DIR = str(VECTOR_STORE_DIR)  # Chemin court et simple
    
    # Pour debug
    DEBUG_PATHS = {
        'base_dir': str(BASE_DIR),
        'vector_store_dir': str(VECTOR_STORE_DIR),
        'vector_store_exists': os.path.exists(str(VECTOR_STORE_DIR)),
        'temp_dir': tempfile.gettempdir()
    }