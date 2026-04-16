import chromadb
from text_chunker import text_extractor, chunk_by_headings, prepare_chunks
from embeddings import embed_documents, embed_query

# Initialize DB
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# Optional: reset
# chroma_client.delete_collection(name="Resume")

collection = chroma_client.get_or_create_collection(name="Resume")

# Process resume
text = text_extractor(r"Resume\Ritvik Prathapani.pdf")
chunks = chunk_by_headings(text)
formatted_chunks = prepare_chunks(chunks)

# Embed + store
embeddings = embed_documents(formatted_chunks)

if len(collection.get()["ids"]) == 0:
    collection.add(
        ids=[f"resume_chunk_{i}" for i in range(len(formatted_chunks))],
        documents=formatted_chunks,
        embeddings=embeddings
    )

# Query
query_embedding = embed_query("selinium tester")

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

for doc, dist in zip(results["documents"][0], results["distances"][0]):
    print(f"Distance: {dist:.4f}")
    print(doc)
    print("-" * 50)