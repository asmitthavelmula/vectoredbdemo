# Vector Database & AI Similarity Demo

A beginner-friendly, educational repository designed to teach developers the core concepts behind vectors, embeddings, cosine similarity, and vector databases like ChromaDB.

## Overview

This project provides a hands-on, step-by-step guide to understanding how AI comprehends data through numerical representations (vectors). It starts with basic 2D vectors and progressively builds up to a full-fledged semantic search application using a real vector database.

## Learning Path

The repository is structured as a series of educational scripts. It is recommended to go through them in order to build a foundational understanding.

1.  **[1_vectors_intro.py](./demos/1_vectors_intro.py)**: Introduces the fundamental concept of vectors as lists of numbers representing features. Uses a simple fruit example and `matplotlib` to visualize vectors in a 2D space.

2.  **[2_vector_similarity.py](./demos/2_vector_similarity.py)**: Explains **Cosine Similarity**, the mathematical method used to determine how "similar" two vectors are. Compares simple vectors for items like "pizza" and "laptop" to show the concept in action.

3.  **[3_ai_examples.py](./demos/3_ai_examples.py)**: Bridges the gap from simple vectors to AI **Embeddings**. Uses a real `sentence-transformer` model to convert words into high-dimensional vectors and demonstrates how semantically similar words are closer in vector space.

4.  **[4_chromadb_demo.py](./demos/4_chromadb_demo.py)**: Provides a hands-on demonstration of **ChromaDB**. It shows how to add documents to a vector database and perform a semantic search, abstracting away the complexities of vectorization and similarity calculations.

## Project Structure

The repository is organized to be clean and easy to navigate for beginners.

```
vectordb_demo/
│
├── data/
│   └── products.csv          # Sample product data for the web app.
│
├── chroma_db/                # Directory where ChromaDB stores its persistent data.
│
├── demos/                    # Contains the educational Python scripts.
│   ├── 1_vectors_intro.py
│   ├── 2_vector_similarity.py
│   ├── 3_ai_examples.py
│   └── 4_chromadb_demo.py
│
├── templates/
│   └── index.html            # The HTML template for the Flask web app.
│
├── app.py                    # The main Flask application for the search interface.
├── import_products.py        # Script to import data from products.csv into ChromaDB.
├── requirements.txt          # A list of all Python dependencies for the project.
└── README.md                 # This file!
```

## Installation

To get started with this project, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd vectordb_demo
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Running the Demos

Run the educational scripts in order to gain a step-by-step understanding of the core concepts.

```bash
python demos/1_vectors_intro.py
python demos/2_vector_similarity.py
python demos/3_ai_examples.py
python demos/4_chromadb_demo.py
```

## Running the Web App

The final project is a web application that provides a semantic search interface for products.

**Step 1: Import the Product Data**

First, you need to populate the ChromaDB database with the product data from `data/products.csv`. Run the import script:

```bash
python import_products.py
```

This will create the `chroma_db/` directory and store the vectorized product information.

**Step 2: Run the Flask Server**

Once the data is imported, you can start the web application:

```bash
python app.py
```

The application will be available at **http://127.0.0.1:5001**.

## Key Concepts

This repository is designed to teach the following key concepts:

-   **Vectors**: How data can be represented as lists of numbers (coordinates) in a high-dimensional space.
-   **Embeddings**: The process of using AI models to convert complex data like text into meaningful vectors.
-   **Cosine Similarity**: A metric used to measure the similarity between two vectors based on the angle between them.
-   **Vector Databases**: Specialized databases like ChromaDB that are optimized for storing, indexing, and searching through high-dimensional vectors, enabling powerful semantic search applications.
