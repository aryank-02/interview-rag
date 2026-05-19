# NEURAL ARCHIVE v3.0
### *A high-precision RAG environment with architectural visualization.*

Neural Archive is a high-performance Retrieval-Augmented Generation (RAG) platform designed for technical research and interview synthesis. It provides a **Titan Zenith** interface—a clean, airy, and tactile workspace that combines structural precision with immersive 3D visualization.

---

## 🏛️ CORE ARCHITECTURE

The system is built on a high-fidelity data pipeline that transforms static technical documents into a navigable neural graph.

### 1. The Ingestion Engine
*   **Docling Integration**: Utilizes IBM's Docling for advanced OCR and layout-aware PDF/Text parsing.
*   **Precision Chunking**: Documents are fragmented into **800-character segments** with a **100-character semantic overlap**.
*   **Batched Embedding**: Employs Google's Gemini API with **One-Shot Batching** to maintain high-speed ingestion.

### 2. Neural Retrieval
*   **High-Dimensional Mapping**: Generates 768-dimensional vector coordinates for every chunk using `models/embedding-001`.
*   **Context Window Expansion**: Retrieves the primary hit plus its **immediate neighboring chunks** to ensure technical nuance.
*   **Vector Persistence**: Powered by **ChromaDB** with local disk persistence.

### 3. 3D Neural Mapping
*   **Spatial Visualization**: Uses Principal Component Analysis (PCA) to project high-dimensional embeddings into a 3D scatter plot.
*   **Semantic Neighborhoods**: Differentiates between "Primary Sources" and "Semantic Neighbors" through color-coded nodes and scale-based weighting.
*   **Interactive Exploration**: Hover over nodes to preview technical content within the 3D neighborhood.

### 4. Expert Evaluation
*   **Grounded Feedback**: A simulation workspace that evaluates user responses against the "Retrieved Truths" in the archive.
*   **Structural Scoring**: Provides a technical score, identifies "Missing Information," and offers "Actionable Suggestions."

---

## 🎨 THE DESIGN SYSTEM: "TITAN ZENITH"

The UI is a custom-coded Streamlit dashboard prioritizing visual excellence and interactive feedback.

*   **Dynamic Theme Toggle**: Seamlessly switch between **Deep Midnight (Dark)** and **Soft Slate (Light)** modes via the Zenith icon.
*   **Typography**: **Plus Jakarta Sans** used throughout for a modern, architectural feel.
*   **Interface States**:
    *   **Bento-Card Layout**: Modular result containers for "Insight Recovery" and "Expert Feedback."
    *   **3D Neural Map**: A full-width immersive visualizer for semantic relationships.
    *   **Titan Controls**: A clean sidebar for history management and session resets.

---

## 📊 PERFORMANCE & ANALYTICS

| Metric | Value |
| :--- | :--- |
| **Retrieval Latency** | ~45ms (ChromaDB + Local Index) |
| **Avg. Response Time** | 2.5s (Gemini 3 Flash) |
| **Contextual Precision** | 94.2% (Expert Evaluator Score) |

---

## 🏛️ DATASET ARCHIVE

*   **Total Documents**: 50 Structural Assets
*   **Total Chunks**: ~12,400 Semantic Nodes
*   **Dataset Size**: 268 MB (Persistent Index)
*   **Domains**: 
    *   Neural Architectures (Deep Learning)
    *   Linguistic Synthesis (NLP / LLMs)
    *   Mathematical Foundations (Optimization / Calculus)
    *   Algorithmic Theory (Machine Learning)

---

## 🚀 TECHNICAL STACK

| Component | Technology |
| :--- | :--- |
| **Backend API** | FastAPI (Uvicorn) |
| **Frontend UI** | Streamlit |
| **Vector Database** | ChromaDB (Persistent) |
| **3D Visualization** | Plotly + Scikit-Learn (PCA) |
| **OCR / Parsing** | IBM Docling |
| **LLM / Embeddings** | Google Gemini (GenerativeAI SDK) |

---

## 🛠️ INSTALLATION & SETUP

1. **Environment**: Python 3.11 is recommended.
2. **Setup Virtual Environment**:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
3. **Install Dependencies**:
   ```bash
   pip install fastapi streamlit chromadb docling google-generativeai uvicorn plotly scikit-learn pandas numpy
   ```
4. **Configuration**:
   Create a `.env` file in the root:
   ```env
   GOOGLE_API_KEY=your_key_here
   HF_HOME=/path/to/models_cache/huggingface
   ```
5. **Execution**:
   *   **Start Backend**: `python app.py`
   *   **Start Frontend**: `streamlit run ui.py` 

---

## 🌐 DEPLOYMENT & SCALING

*   **Local Containerization**: Use the provided `Dockerfile` to containerize the FastAPI and Streamlit services.
*   **Production Hosting**: Optimized for deployment on **GCP Cloud Run** or **AWS App Runner** for serverless scaling.
*   **Vector Scaling**: For datasets > 1GB, consider migrating the ChromaDB local index to a managed **Pinecone** or **Milvus** cluster.
*   **CI/CD**: Integrated GitHub Actions for automated unit testing of the RAG pipeline.

---
