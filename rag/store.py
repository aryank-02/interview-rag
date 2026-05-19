import chromadb
import json
import os
from rag.embed import get_embedding

# Store the DB in the db/ directory
db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db")
chroma_client = chromadb.PersistentClient(path=db_path)
collection = chroma_client.get_or_create_collection("interview")

def load_data():
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "interview_data.json")
    with open(data_path) as f:
        return json.load(f)

def index_data():
    data = load_data()

    for i, item in enumerate(data):
        text = item["question"] + " " + item["answer"]
        embedding = get_embedding(text)

        collection.add(
            documents=[text],
            embeddings=[embedding],
            ids=[str(i)]
        )

    print("Data indexed successfully!")
