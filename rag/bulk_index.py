import os
import time
import gc
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, AcceleratorOptions
from rag.store import collection
import google.generativeai as genai

# Optimized for Live Environment
LIVE_CHUNK_SIZE = 800  # Smaller for higher precision
LIVE_OVERLAP = 100
EMBED_MODEL = "models/gemini-embedding-001"

# Initialize GenAI (Make sure GOOGLE_API_KEY is in environment)
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def index_file(file_path):
    """
    High-Speed Ingestion Pipeline:
    1. Converts PDF/DOCX to Markdown using Docling.
    2. Precise chunking (800 chars).
    3. One-Shot Batched Embedding (Fast & Quota Friendly).
    """
    fname = os.path.basename(file_path)
    # Clean ID for the database
    file_id_base = fname.replace(".", "_").replace(" ", "_")
    
    # Check if already indexed
    try:
        if collection.get(ids=[f"{file_id_base}_0"])['ids']:
            print(f"⏭️ Skipping {fname} (Already in DB)")
            return
    except: pass

    print(f"⚡ Live Ingesting: {fname}...")

    # 1. SETUP CONVERTER (Fast Mode)
    # We prioritize speed for live uploads
    opts = PdfPipelineOptions()
    opts.accelerator_options = AcceleratorOptions(num_threads=4)
    opts.do_ocr = False 
    opts.do_table_structure = True 
    
    try:
        converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        result = converter.convert(file_path)
        content = result.document.export_to_markdown()
    except Exception as e:
        print(f"  ❌ Conversion Failed: {e}")
        return

    # 2. PRECISION CHUNKING
    if content:
        # Split into smaller pieces for more accurate retrieval
        all_chunks = [content[i:i+LIVE_CHUNK_SIZE] for i in range(0, len(content), LIVE_CHUNK_SIZE - LIVE_OVERLAP)]
        all_chunks = [c.strip() for c in all_chunks if c.strip()] 
        
        if not all_chunks:
            print(f"  ⚠️ No text extracted from {fname}")
            return

        print(f"  🧠 Vectorizing {len(all_chunks)} chunks using One-Shot Batched API...")
        
        # 3. ONE-SHOT BATCHED EMBEDDING
        # Gemini handles up to 100 chunks per request.
        batch_size = 100 
        for i in range(0, len(all_chunks), batch_size):
            current_batch = all_chunks[i:i + batch_size]
            
            try:
                # The One-Shot Call
                response = genai.embed_content(
                    model=EMBED_MODEL,
                    content=current_batch,
                    task_type="retrieval_document"
                )
                embeddings = response['embedding']
                
                # Batch add to ChromaDB
                ids = [f"{file_id_base}_{j}" for j in range(i, i + len(current_batch))]
                collection.add(
                    documents=current_batch,
                    embeddings=embeddings,
                    ids=ids
                )
                print(f"  ✨ Batch {i//batch_size + 1} processed ({len(current_batch)} chunks).")
                
            except Exception as e:
                print(f"  ❌ Batch Embedding failed: {e}")
                # Fallback to slow single-chunk retry if the whole batch fails
                for k, single_chunk in enumerate(current_batch):
                    try:
                        time.sleep(1) # Extra safety
                        res = genai.embed_content(model=EMBED_MODEL, content=single_chunk, task_type="retrieval_document")
                        collection.add(documents=[single_chunk], embeddings=[res['embedding']], ids=[f"{file_id_base}_{i+k}"])
                    except: pass

        print(f"  ✅ {fname} is now live and searchable!")
    
    # Cleanup memory
    gc.collect()

if __name__ == "__main__":
    # This block allows running indexing from CLI manually
    import sys
    if len(sys.argv) > 1:
        target = sys.argv[1]
        if os.path.isfile(target):
            index_file(target)
        elif os.path.isdir(target):
            for f in os.listdir(target):
                if f.lower().endswith((".pdf", ".docx", ".txt")):
                    index_file(os.path.join(target, f))
