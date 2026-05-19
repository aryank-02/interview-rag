import os
import shutil
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from rag.retrieve import retrieve
from rag.generate import generate_answer
from rag.evaluate import evaluate_answer
from rag.bulk_index import index_file
from rag.store import collection
from pydantic import BaseModel
from typing import List

app = FastAPI(title="🚀 AI Interview Assistant Pro")

# Security: CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In strict production, replace with specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directories
RAW_DIR = "data/raw"
os.makedirs(RAW_DIR, exist_ok=True)

class AskRequest(BaseModel):
    query: str

class EvaluateRequest(BaseModel):
    query: str
    user_answer: str

@app.get("/")
def home():
    return {
        "status": "online",
        "version": "2.0.0 (Docling Enabled)",
        "stats": {
            "total_chunks": collection.count()
        }
    }

@app.post("/ask")
def ask_question(request: AskRequest):
    data = retrieve(request.query)
    docs = data["documents"]
    context = "\n".join(docs) if docs else "No specific context found."
    answer = generate_answer(request.query, context)
    return {
        "question": request.query,
        "answer": answer,
        "context": docs, # Original sources (Top 3 expanded)
        "map_embeddings": data["all_map_embeddings"], # Top 15 for map
        "map_docs": data["all_map_docs"], # Top 15 for hover
        "is_source": data["is_source"] # Boolean mask
    }

@app.post("/evaluate")
def evaluate(request: EvaluateRequest):
    data = retrieve(request.query)
    docs = data["documents"]
    context = "\n".join(docs) if docs else "No specific context found."
    feedback = evaluate_answer(request.query, context, request.user_answer)
    return {
        "question": request.query,
        "user_answer": request.user_answer,
        "feedback": feedback
    }

@app.post("/upload")
async def upload_files(background_tasks: BackgroundTasks, files: List[UploadFile] = File(...)):
    saved_files = []
    for file in files:
        file_path = os.path.join(RAW_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_files.append(file.filename)
        # Add to background processing so the UI doesn't freeze
        background_tasks.add_task(index_file, file_path)
    
    return {"message": "Files uploaded and indexing started", "files": saved_files}

@app.get("/stats")
def get_stats():
    return {"total_chunks": collection.count()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
