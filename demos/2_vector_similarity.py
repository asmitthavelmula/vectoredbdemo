# 2_vector_similarity.py
# This script explains how to measure similarity between vectors using Cosine Similarity.

import numpy as np

def cosine_similarity(v1, v2):
    """
    Cosine Similarity measures the cosine of the angle between two vectors.
    It ranges from -1 (exactly opposite) to 1 (exactly the same).
    A value of 0 indicates orthogonality (the vectors are unrelated).

    Formula: (A · B) / (||A|| * ||B||)
    """
    # Ensure input vectors are numpy arrays
    v1 = np.array(v1)
    v2 = np.array(v2)

    # Calculate the dot product of the two vectors
    dot_product = np.dot(v1, v2)

    # Calculate the magnitude (or L2 norm) of each vector
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)

    # Avoid division by zero
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0

    # Calculate the cosine similarity
    similarity = dot_product / (norm_v1 * norm_v2)
    
    return similarity

# Let's define some simple vectors. Imagine these represent abstract features.
# For example, Feature 1 could be "savory" and Feature 2 could be "handheld".
pizza = [8, 7]
burger = [7, 6]
laptop = [1, 1]

print("--- Defining Simple Vectors ---")
print(f"Pizza vector:  {pizza}")
print(f"Burger vector: {burger}")
print(f"Laptop vector: {laptop}")
print("\n")


print("--- Calculating Vector Similarity ---")

# Compare Pizza and Burger (Expected: High similarity)
# Their feature values are very close, so their vectors should point in a similar direction.
sim_pizza_burger = cosine_similarity(pizza, burger)
print(f"Similarity between Pizza and Burger: {sim_pizza_burger:.4f}")
print("-> The similarity is very high (close to 1.0). This is because their vector values [8,7] and [7,6] are numerically close, meaning they share similar characteristics in this feature space.")
print("\n")


# Compare Pizza and Laptop (Expected: Low similarity)
# The features of a laptop are very different from a pizza.
sim_pizza_laptop = cosine_similarity(pizza, laptop)
print(f"Similarity between Pizza and Laptop: {sim_pizza_laptop:.4f}")
print("-> The similarity is much lower. The vector [1,1] points in a very different direction from [8,7], indicating they are not alike in this context.")
print("\n")

"""
Conclusion:
Cosine similarity helps us quantify how 'alike' items are based on their features.
A high score means the vectors point in a similar direction, while a low score means they point in different directions.
This is a fundamental concept for search, recommendations, and other AI tasks.
"""
