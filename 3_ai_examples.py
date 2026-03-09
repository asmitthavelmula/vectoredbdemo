# 3_ai_examples.py
# This script demonstrates how AI models turn text into meaningful vectors called embeddings.

from sentence_transformers import SentenceTransformer
import numpy as np

# --- What are Embeddings? ---
"""
In the previous scripts, we manually created vectors like [8, 7] for "Pizza".
In real AI, we use powerful models to automatically create these vectors.
These vectors are called "Embeddings".

An embedding is a high-dimensional vector that numerically represents the meaning
and context of a piece of data (like text, images, or sound).

Words with similar meanings will have vectors that are "close" to each other.
"""

# --- Why are Embeddings High-Dimensional? ---
"""
Our simple fruit and food examples used only 2 dimensions (e.g., sweetness, savory).
Real AI models use hundreds or thousands of dimensions.

This high dimensionality allows the model to capture very complex and subtle
semantic features. For example, a dimension might represent:
- Formality (e.g., "hello" vs. "sup")
- Object type (e.g., "animal" vs. "vehicle")
- Sentiment (e.g., "happy" vs. "sad")
- And thousands of other abstract concepts the model learns from data.
"""

def cosine_similarity(v1, v2):
    """Calculates cosine similarity between two vectors."""
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2)

# 1. Load a pre-trained Sentence Transformer model
# This model is trained to understand the meaning of words and sentences.
# `all-MiniLM-L6-v2` is a popular, lightweight model that creates 384-dimensional vectors.
print("Loading the sentence-transformer model...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
print("Model loaded.")

# 2. Define the words we want to convert into embeddings
words = [
    "Pizza",
    "Burger",
    "Laptop",
    "Pasta",
    "Computer"
]

# 3. Generate embeddings for the words
# The model.encode() method takes our list of words and returns a list of vectors.
print("\nGenerating embeddings for the words...")
embeddings = model.encode(words)

# Create a dictionary to easily access each word's embedding
word_embeddings = {word: embedding for word, embedding in zip(words, embeddings)}

# Print the shape of one of the embeddings to show its dimensionality
print(f"The embedding for 'Pizza' is a vector with {word_embeddings['Pizza'].shape[0]} dimensions.")

# 4. Calculate and display cosine similarity
print("\n--- Comparing Semantic Similarity ---")

# Compare food items (expected to be similar)
sim_pizza_burger = cosine_similarity(word_embeddings["Pizza"], word_embeddings["Burger"])
sim_pizza_pasta = cosine_similarity(word_embeddings["Pizza"], word_embeddings["Pasta"])
print(f"Similarity between 'Pizza' and 'Burger': {sim_pizza_burger:.4f}")
print(f"Similarity between 'Pizza' and 'Pasta':  {sim_pizza_pasta:.4f}")
print("-> As expected, the food items are semantically close to each other.\n")

# Compare tech items (expected to be similar)
sim_laptop_computer = cosine_similarity(word_embeddings["Laptop"], word_embeddings["Computer"])
print(f"Similarity between 'Laptop' and 'Computer': {sim_laptop_computer:.4f}")
print("-> Tech items are also very similar to each other.\n")

# Compare a food item with a tech item (expected to be dissimilar)
sim_pizza_laptop = cosine_similarity(word_embeddings["Pizza"], word_embeddings["Laptop"])
print(f"Similarity between 'Pizza' and 'Laptop': {sim_pizza_laptop:.4f}")
print("-> The similarity between a food item and a tech item is very low, because their meanings are unrelated.\n")

"""
Conclusion:
AI uses embeddings to understand the *meaning* of data, not just keywords.
By representing data as vectors, we can perform powerful semantic operations,
like finding similar items, which is the foundation of modern search and recommendation systems.
"""
