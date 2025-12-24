import os
import json
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from pathlib import Path

from config import Config
from src.document_processor import DocumentProcessor
from src.embeddings import EmbeddingManager
from src.retriever import HybridRetriever
from src.generator import ResponseGenerator

# Initialiser l'application Flask
app = Flask(__name__)
app.config.from_object(Config)

# Initialiser les composants
config = Config()
doc_processor = DocumentProcessor(config)
embedding_manager = EmbeddingManager(config)
retriever = HybridRetriever(embedding_manager)
response_generator = ResponseGenerator(config)

# Variables globales pour l'état de l'application
current_document = None
document_metadata = {}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return jsonify({'error': 'Aucun fichier'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'Aucun fichier sélectionné'}), 400
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                # Traiter le document
                global current_document, document_metadata
                
                print(f"Traitement du document: {filename}")
                
                # Extraire le texte
                text, metadata = doc_processor.extract_text_from_pdf(filepath)
                
                # Découper en chunks
                chunks = doc_processor.chunk_text(text, metadata)
                
                # Créer les embeddings
                embeddings = embedding_manager.create_embeddings(chunks)
                
                # Créer l'index FAISS
                embedding_manager.create_faiss_index(embeddings)
                
                # Construire l'index BM25
                retriever.build_bm25_index(chunks)
                
                # Sauvegarder le vector store
                index_path, metadata_path = embedding_manager.save_vector_store(filename)
                
                # Mettre à jour l'état
                current_document = filename
                document_metadata = {
                    'filename': filename,
                    'total_pages': metadata['total_pages'],
                    'total_chunks': len(chunks),
                    'processed_at': datetime.now().isoformat(),
                    'index_path': index_path,
                    'metadata_path': metadata_path
                }
                
                # Sauvegarder les métadonnées
                metadata_file = os.path.join(app.config['PROCESSED_DIR'], f"{Path(filename).stem}_info.json")
                with open(metadata_file, 'w') as f:
                    json.dump(document_metadata, f, indent=2)
                
                return jsonify({
                    'success': True,
                    'filename': filename,
                    'total_pages': metadata['total_pages'],
                    'total_chunks': len(chunks),
                    'message': f'Document traité avec succès! {len(chunks)} chunks créés.'
                })
                
            except Exception as e:
                return jsonify({'error': str(e)}), 500
        
        return jsonify({'error': 'Type de fichier non supporté'}), 400
    
    return render_template('upload.html')

@app.route('/ask', methods=['POST'])
def ask_question():
    if not current_document:
        return jsonify({'error': 'Aucun document chargé. Veuillez d\'abord téléverser un document.'}), 400
    
    data = request.get_json()
    question = data.get('question', '').strip()
    
    if not question:
        return jsonify({'error': 'Question vide'}), 400
    
    try:
        # Récupérer les passages pertinents
        retrieved_results = retriever.retrieve(
            question, 
            k=config.TOP_K_RESULTS
        )
        
        # Filtrer par seuil de similarité
        filtered_results = [
            r for r in retrieved_results 
            if r['combined_score'] >= config.SIMILARITY_THRESHOLD
        ]
        
        if not filtered_results:
            return jsonify({
                'answer': "Je n'ai pas trouvé d'information pertinente dans le document pour répondre à cette question.",
                'sources': [],
                'confidence': 0
            })
        
        # Formater le contexte
        context = retriever.format_context(filtered_results)
        
        # Générer la réponse
        generation_result = response_generator.generate_response(question, context)
        
        # Préparer les sources
        sources = []
        for result in filtered_results:
            sources.append({
                'text': result['text'][:200] + '...' if len(result['text']) > 200 else result['text'],
                'page': result['estimated_page'],
                'confidence': round(result['combined_score'] * 100, 2),
                'position': result['position']
            })
        
        return jsonify({
            'answer': generation_result['response'],
            'sources': sources,
            'confidence': round(filtered_results[0]['combined_score'] * 100, 2),
            'total_sources': len(filtered_results),
            'document': current_document
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/document_info')
def get_document_info():
    if not current_document:
        return jsonify({'error': 'Aucun document chargé'}), 404
    
    return jsonify({
        'document': current_document,
        'metadata': document_metadata
    })

@app.route('/clear', methods=['POST'])
def clear_document():
    global current_document, document_metadata
    current_document = None
    document_metadata = {}
    
    return jsonify({'success': True, 'message': 'Document déchargé'})

@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    print("""
    ========================================
    Application RAG PDF - Démmarage...
    ========================================
    URL: http://localhost:5000
    ========================================
    """)
    
    # Vérifier et télécharger les modèles si nécessaire
    models_dir = Path('models')
    if not list(models_dir.glob('*')):
        print("Les modèles ne sont pas téléchargés.")
        print("Exécutez: python models/download_models.py")
    
    app.run(debug=True, host='0.0.0.0', port=5000)