from flask import Flask, render_template, request
import chromadb
from chromadb.utils import embedding_functions
import os

app = Flask(__name__)

# Initialize ChromaDB Client
# Use the same database we imported the products into
client = chromadb.PersistentClient(path="./chroma_db")

# Setup Embedding Function
# Same as in the import script
openai_key = os.getenv("OPENAI_API_KEY")
if openai_key:
    emb_fn = embedding_functions.OpenAIEmbeddingFunction(
        api_key=openai_key,
        model_name="text-embedding-3-small"
    )
else:
    emb_fn = embedding_functions.DefaultEmbeddingFunction()

# Get the collection
collection = client.get_or_create_collection(
    name="product_collection",
    embedding_function=emb_fn
)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    query = request.form.get('query', '')
    if not query:
        return render_template('index.html', results=[], query=query)

    # Sanitize query for display
    safe_query = query.strip()

    # Check if user is asking for the total count of products
    count_keywords = ["how many", "count", "total", "number of products", "number of product"]
    is_count_query = any(keyword in safe_query.lower() for keyword in count_keywords)
    
    if is_count_query:
        total_count = collection.count()
        return render_template('index.html', query=safe_query, total_count=total_count)

    # Query ChromaDB for top 5 similar products
    results = collection.query(
        query_texts=[safe_query],
        n_results=5
    )
    
    # Format the results for the template
    formatted_results = []
    if results and results['documents'] and results['documents'][0]:
        for i in range(len(results['documents'][0])):
            formatted_results.append({
                'document': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i],
                'id': results['ids'][0][i]
            })
        
    return render_template('index.html', query=safe_query, results=formatted_results, results_count=len(formatted_results))

if __name__ == '__main__':
    app.run(debug=True, port=5001)
