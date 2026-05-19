import google.generativeai as genai
from config import EMBED_MODEL

def get_embedding(text):
    result = genai.embed_content(
        model=EMBED_MODEL,
        content=text,
        task_type="retrieval_document"
    )
    return result['embedding']
