# 4_chromadb_demo.py
# This script provides a hands-on demonstration of ChromaDB, a vector database.

import chromadb

# --- What is a Vector Database? ---
"""
A vector database is a specialized database designed to store and search through
high-dimensional vectors (embeddings) efficiently.

Instead of traditional keyword-based search, it performs "semantic search",
finding results based on meaning and context.

Key Operations:
1. Storing vectors along with their associated data (metadata).
2. Indexing vectors for fast similarity search (e.g., using algorithms like HNSW).
3. Retrieving the most similar vectors for a given query vector.
"""

# 1. Initialize the ChromaDB Client
# We will use an in-memory instance of ChromaDB, which is great for quick demos.
# For persistent storage, you would use `chromadb.PersistentClient(path="/path/to/db")`
print("Initializing ChromaDB client...")
client = chromadb.Client()
print("Client initialized.")

# 2. Create a Collection
# A collection is like a table in a traditional database.
# It stores your vectors and documents.
print("\nCreating a collection named 'products'...")
# Chroma will use its default embedding model if none is specified.
collection = client.get_or_create_collection(name="products")
print("Collection created.")

# 3. Add Documents to the Collection
# When you add documents, ChromaDB automatically handles two key steps:
#   a. Vectorization: It converts the text documents into embeddings (vectors).
#   b. Indexing: It stores these vectors in a way that makes searching fast.
print("\nAdding documents to the collection...")
collection.add(
    documents=[
        "Red running shoes for men",
        "High-performance gaming laptop with RGB keyboard",
        "Noise-cancelling wireless headphones",
        "Portable Bluetooth speaker with deep bass"
    ],
    # Each document needs a unique ID
    ids=["item1", "item2", "item3", "item4"]
)
print("Documents added successfully.")

# 4. Perform a Similarity Search (Query)
# This is the core function of a vector database.
# We provide a query text, and ChromaDB finds the most semantically similar documents.

query_text = "running shoes for sports"
print(f"\n--- Performing a similarity search for: '{query_text}' ---")

# How it works:
# 1. The query text ("running shoes for sports") is converted into a query vector.
# 2. ChromaDB searches its index for the vectors that are closest to the query vector.
# 3. It returns the original documents associated with those vectors.

results = collection.query(
    query_texts=[query_text],
    n_results=3  # Return the top 3 most similar documents
)

print("\n--- Search Results ---")

# The results contain the documents, their similarity scores (distances), and other metadata.
# A lower distance score means higher similarity.
for i, doc in enumerate(results['documents'][0]):
    distance = results['distances'][0][i]
    print(f"Result {i+1}:")
    print(f"  Document: {doc}")
    print(f"  Similarity Score (Distance): {distance:.4f}")

print("\nNotice that 'Red running shoes for men' was the top result, even though our query didn't use the words 'red' or 'men'. This is the power of semantic search!")

"""
Conclusion:
Vector databases like ChromaDB abstract away the complexity of vectorization and
similarity search. They provide a simple API to build powerful semantic search
applications with just a few lines of code.
"""
