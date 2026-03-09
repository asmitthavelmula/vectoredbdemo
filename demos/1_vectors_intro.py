# 1_vectors_intro.py
# This script explains what vectors are in the context of AI and Data Science.
import matplotlib.pyplot as plt

"""
What is a Vector?
In simple terms, a vector is just a list of numbers.
In AI, these numbers represent 'features' or 'characteristics' of data.

Example: Representing Fruits as Vectors
Let's say we want to represent fruits based on two features:
1. Sweetness (0 to 10)
2. Sourness (0 to 10)
"""

# Defining vectors for different fruits [Sweetness, Sourness]
fruits = {
    "Apple": [7, 3],
    "Lemon": [2, 9],
    "Orange": [6, 4],
    "Mango": [9, 1]
}

print("--- Vector Representations ---")
for fruit, vector in fruits.items():
    print(f"{fruit} vector: {vector} (Sweetness: {vector[0]}, Sourness: {vector[1]})")

"""
Why do we use vectors?
By converting data into numbers, we can use math to:
- Compare items (How similar is an orange to a lemon?)
- Group items (Cluster sweet fruits together)
- Find patterns (Predict if a new fruit is sweet or sour)
"""

def plot_vectors(fruit_vectors):
    """
    Plots the fruit vectors on a 2D chart using matplotlib.
    """
    print("\n--- Visualizing Vectors ---")
    
    fig, ax = plt.subplots()
    
    # Get x and y coordinates
    x_coords = [v[0] for v in fruit_vectors.values()]
    y_coords = [v[1] for v in fruit_vectors.values()]
    labels = list(fruit_vectors.keys())

    # Scatter plot
    ax.scatter(x_coords, y_coords, s=100) # s is marker size

    # Add labels to each point
    for i, label in enumerate(labels):
        ax.annotate(label, (x_coords[i], y_coords[i]), textcoords="offset points", xytext=(0,10), ha='center')

    # Set chart titles and labels
    ax.set_xlabel("Sweetness")
    ax.set_ylabel("Sourness")
    ax.set_title("Fruits Represented as 2D Vectors")
    
    # Set axis limits
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    
    # Add grid
    ax.grid(True)
    
    print("Displaying plot... (Close the plot window to continue)")
    plt.show()


if __name__ == "__main__":
    plot_vectors(fruits)
