"""
FastAPI server for N8N Vector Database
Quick hackathon deployment - serves ChromaDB via REST API
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import chromadb
import os
import logging
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="N8N Knowledge API",
    description="Vector database API for N8N documentation and templates",
    version="1.0.0"
)

# Add CORS for web access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
db_client = None
collection = None

class QueryRequest(BaseModel):
    query: str
    n_results: Optional[int] = 5
    filter_source: Optional[str] = None  # 'documentation', 'template', or None
    filter_type: Optional[str] = None    # content type filter

class QueryResponse(BaseModel):
    query: str
    results: List[Dict]
    total_results: int

@app.on_event("startup")
async def startup_event():
    """Initialize ChromaDB connection on startup"""
    global db_client, collection
    
    try:
        # Try to load from different possible paths
        db_paths = [
            "./minimal_chroma_db",
            "/app/minimal_chroma_db",
            "./n8n_combined_chroma_db",
            "/app/n8n_combined_chroma_db", 
            os.getenv("CHROMA_DB_PATH", "./minimal_chroma_db")
        ]
        
        for db_path in db_paths:
            if os.path.exists(db_path):
                logger.info(f"Loading ChromaDB from: {db_path}")
                db_client = chromadb.PersistentClient(path=db_path)
                collection = db_client.get_collection("n8n_combined_knowledge")
                logger.info(f"Successfully loaded collection with {collection.count()} documents")
                return
        
        raise Exception("ChromaDB database not found in any expected location")
        
    except Exception as e:
        logger.error(f"Failed to initialize ChromaDB: {e}")
        raise

@app.get("/")
async def root():
    """API health check"""
    return {
        "message": "N8N Knowledge API is running!",
        "status": "healthy",
        "total_documents": collection.count() if collection else 0,
        "endpoints": [
            "/query - POST: Search the knowledge base",
            "/stats - GET: Database statistics", 
            "/docs - GET: API documentation"
        ]
    }

@app.get("/stats")
async def get_stats():
    """Get database statistics"""
    if not collection:
        raise HTTPException(status_code=503, detail="Database not initialized")
    
    try:
        # Get some sample data to analyze
        sample_data = collection.get(limit=100)
        
        # Count source types and content types
        source_types = {}
        content_types = {}
        
        for metadata in sample_data['metadatas']:
            source = metadata.get('source_type', 'unknown')
            content = metadata.get('content_type', metadata.get('template_type', 'unknown'))
            
            source_types[source] = source_types.get(source, 0) + 1
            content_types[content] = content_types.get(content, 0) + 1
        
        return {
            "total_documents": collection.count(),
            "source_types": source_types,
            "content_types": content_types,
            "sample_size": len(sample_data['documents'])
        }
        
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def query_knowledge(request: QueryRequest):
    """Search the N8N knowledge base"""
    if not collection:
        raise HTTPException(status_code=503, detail="Database not initialized")
    
    try:
        # Build where clause for filtering
        where_clause = {}
        
        if request.filter_source:
            where_clause["source_type"] = request.filter_source
            
        if request.filter_type:
            # Try both content_type and template_type
            where_clause = {
                "$or": [
                    {"content_type": request.filter_type},
                    {"template_type": request.filter_type}
                ]
            }
        
        # Perform the search
        results = collection.query(
            query_texts=[request.query],
            n_results=min(request.n_results, 20),  # Limit max results
            where=where_clause if where_clause else None
        )
        
        # Format results
        formatted_results = []
        for i, doc in enumerate(results['documents'][0]):
            metadata = results['metadatas'][0][i]
            distance = results['distances'][0][i]
            
            formatted_results.append({
                "content": doc,
                "metadata": metadata,
                "similarity_score": 1 - distance,  # Convert distance to similarity
                "distance": distance,
                "title": metadata.get('title', 'Untitled'),
                "url": metadata.get('url', ''),
                "source_type": metadata.get('source_type', 'unknown'),
                "content_type": metadata.get('content_type', metadata.get('template_type', 'unknown'))
            })
        
        return QueryResponse(
            query=request.query,
            results=formatted_results,
            total_results=len(formatted_results)
        )
        
    except Exception as e:
        logger.error(f"Error querying database: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search/{query}")
async def simple_search(query: str, limit: int = 5):
    """Simple GET endpoint for quick searches"""
    request = QueryRequest(query=query, n_results=limit)
    return await query_knowledge(request)

@app.get("/templates")
async def get_templates(limit: int = 10):
    """Get workflow templates specifically"""
    request = QueryRequest(
        query="workflow template automation", 
        n_results=limit, 
        filter_source="template"
    )
    return await query_knowledge(request)

@app.get("/nodes/{node_name}")
async def get_node_info(node_name: str):
    """Get information about a specific N8N node"""
    request = QueryRequest(
        query=f"{node_name} node configuration setup",
        n_results=5,
        filter_type="node_documentation"
    )
    return await query_knowledge(request)

if __name__ == "__main__":
    # For local development
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0", 
        port=port,
        log_level="info"
    )