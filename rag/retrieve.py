from rag.store import collection
from rag.embed import get_embedding
import re

def retrieve(query, k=3, k_neighborhood=20, expand_window=1):
    """
    Neighborhood Retrieval:
    1. Finds the top 20 neighbors for map visualization.
    2. Tags the top 'k' (3) as primary sources for the answer.
    """
    query_embedding = get_embedding(query)
    
    # Get the neighborhood (15 results)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k_neighborhood,
        include=['embeddings', 'documents', 'metadatas']
    )
    
    if not results["ids"] or not results["ids"][0]:
        return {"documents": [], "embeddings": [], "is_source": []}

    all_ids = results["ids"][0]
    all_docs = results["documents"][0]
    all_embeddings = results["embeddings"][0]
    
    # Tagging: Top 'k' are sources
    is_source = [i < k for i in range(len(all_ids))]
    
    # Generate expanded docs only for the primary sources (Top 3)
    source_docs_expanded = []
    for i in range(k):
        if i >= len(all_ids): break
        chunk_id = all_ids[i]
        match = re.match(r"(.+)_(\d+)$", chunk_id)
        if not match:
            source_docs_expanded.append(all_docs[i])
            continue
            
        base_name, index = match.groups()
        index = int(index)
        neighbor_ids = [f"{base_name}_{j}" for j in range(index - expand_window, index + expand_window + 1)]
        neighbor_data = collection.get(ids=neighbor_ids)
        
        if neighbor_data["documents"]:
            docs_dict = dict(zip(neighbor_data["ids"], neighbor_data["documents"]))
            full_context = "\n[Next Chunk Content]\n".join([docs_dict[nid] for nid in neighbor_ids if nid in docs_dict])
            source_docs_expanded.append(full_context)
        else:
            source_docs_expanded.append(all_docs[i])

    return {
        "documents": source_docs_expanded, # For the LLM Answer (Top 3)
        "all_map_docs": [str(d) for d in all_docs], # For the Map (Top 15)
        "all_map_embeddings": [list(e) for e in all_embeddings],
        "is_source": is_source
    }
