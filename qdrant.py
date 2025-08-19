from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid
import os

# 1. List of PDFs
pdf_files = [
    'comedogenic_ingredients.pdf','skincareRoutine.pdf'
]

# 2. Connect to Qdrant
qdrant_client = QdrantClient(
     url=os.get_env('Qdrant_url'),
    api_key=os.get_env('Qdrant_key')      
)

collection_name = "skincare_vectors"

# Create collection once
qdrant_client.recreate_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)

# 3. Sentence Transformer
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# 4. Chunking function
def create_chunk(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# 5. Loop through PDFs
for pdf_path in pdf_files:
    reader = PdfReader(pdf_path)
    file_name = os.path.basename(pdf_path)

    # Extract text
    raw_text = "\n".join([
        page.extract_text().strip()
        for page in reader.pages if page.extract_text()
    ])

    # Chunk
    chunks = create_chunk(raw_text)

    # Embed
    vectors = embedding_model.encode(chunks).astype("float32")

    # Upload to Qdrant
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "chunk": chunk,
                "source": file_name 
            }
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    qdrant_client.upsert(collection_name=collection_name, points=points)

print("All PDFs processed and uploaded to Qdrant.")
