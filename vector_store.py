from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Read documents
with open("document.txt", "r", encoding="utf-8") as file:
    documents = [line.strip() for line in file.readlines() if line.strip()]

# Create embeddings
embeddings = embedding_model.encode(documents)

# Convert to NumPy
embedding_array = np.array(embeddings).astype("float32")

# Create FAISS index
index = faiss.IndexFlatL2(embedding_array.shape[1])
index.add(embedding_array)


def search_documents(query, top_k=2):
    query_embedding = embedding_model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = index.search(query_embedding, top_k)

    results = [documents[i] for i in indices[0]]

    return results