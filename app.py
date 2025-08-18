import os
import chromadb
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.responses import JSONResponse
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader
import csv
from io import StringIO
from typing import Optional, List
from pydantic import BaseModel

# Initialize FastAPI
app = FastAPI(
    title="Document Query API",
    description="API for uploading and querying documents using ChromaDB and sentence embeddings",
    version="1.0.0"
)

# Configuration
SIMILARITY_THRESHOLD = 0.5  # Minimum similarity score to consider a match
TOP_K_RESULTS = 3  # Number of chunks to retrieve for context
CHROMA_DB_PATH = "./data/chroma"

# Ensure the ChromaDB directory exists
os.makedirs(CHROMA_DB_PATH, exist_ok=True)

# Initialize ChromaDB (local vector DB)
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
collection = chroma_client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}  # Using cosine similarity
)

# Load local embeddings model
try:
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
except Exception as e:
    raise Exception(f"Failed to load embedding model: {str(e)}")

# Text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""]
)

class QueryRequest(BaseModel):
    question: str
    threshold: Optional[float] = SIMILARITY_THRESHOLD
    top_k: Optional[int] = TOP_K_RESULTS

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    scores: List[float]
    status: str

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Handle file uploads and process them into the vector store"""
    try:
        text = ""
        
        # Validate file type
        valid_extensions = {".txt", ".pdf", ".csv"}
        file_extension = os.path.splitext(file.filename)[1].lower()
        if file_extension not in valid_extensions:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Supported formats: PDF, TXT, CSV"
            )
        
        # Extract text based on file type
        if file_extension == ".txt":
            text = (await file.read()).decode("utf-8", errors="ignore")
        
        elif file_extension == ".pdf":
            reader = PdfReader(file.file)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        
        elif file_extension == ".csv":
            content = (await file.read()).decode("utf-8", errors="ignore")
            csv_reader = csv.reader(StringIO(content))
            text = "\n".join(", ".join(row) for row in csv_reader)
        
        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="File appears to be empty or could not extract text"
            )
        
        # Split into chunks
        chunks = splitter.split_text(text)
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No valid text chunks could be extracted"
            )
        
        # Embed each chunk
        embeddings = embedder.encode(chunks, show_progress_bar=False).tolist()
        
        # Prepare metadata for each chunk
        metadatas = [{"source": file.filename, "chunk_num": i} for i in range(len(chunks))]
        
        # Store in Chroma
        ids = [f"{file.filename}_{i}" for i in range(len(chunks))]
        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )
        
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "chunks_added": len(chunks),
                "filename": file.filename,
                "total_documents": collection.count()
            }
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing file: {str(e)}"
        )

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query the document store and return answers with sources"""
    try:
        # Validate input
        if not request.question.strip():
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty"
            )
        
        # Embed the question
        question_embedding = embedder.encode(request.question, show_progress_bar=False).tolist()
        
        # Query the vector store
        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=request.top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        # Process results
        distances = results.get("distances", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        
        if not documents or len(documents) == 0:
            return QueryResponse(
                answer="I don't know.",
                sources=[],
                scores=[],
                status="no_match"
            )
        
        # Convert distances to similarities
        similarities = [1 - d for d in distances]
        
        # Filter results based on threshold
        context_chunks = []
        sources = []
        scores = []
        
        for doc, meta, score in zip(documents, metadatas, similarities):
            if score >= request.threshold:
                source_info = {
                    "source": meta.get("source", "unknown"),
                    "chunk_num": meta.get("chunk_num", 0),
                    "score": round(score, 4)
                }
                context_chunks.append(doc)
                sources.append(source_info)
                scores.append(score)
        
        if not context_chunks:
            return QueryResponse(
                answer="I don't know.",
                sources=[],
                scores=[],
                status="no_match"
            )
        
        # Build prompt for LLM (placeholder for actual LLM integration)
        prompt = f"""Answer the question based only on the following context:
        
        Context:
        {'\n\n'.join(context_chunks)}
        
        Question: {request.question}
        
        Answer:"""
        
        # Placeholder answer (replace with actual LLM call in production)
        answer = documents[0] if documents else "I don't know."
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            scores=scores,
            status="success"
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )

@app.get("/stats")
async def get_stats():
    """Get statistics about the document store"""
    try:
        count = collection.count()
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "documents_count": count,
                "vector_store": "ChromaDB",
                "embedding_model": "all-MiniLM-L6-v2"
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error getting stats: {str(e)}"
        )

@app.delete("/reset")
async def reset_database():
    """Reset the entire vector store (for development/testing)"""
    try:
        global collection
        chroma_client.delete_collection("documents")
        collection = chroma_client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        return JSONResponse(
            status_code=200,
            content={"status": "success", "message": "Vector store reset"}
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error resetting database: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)