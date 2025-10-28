"""
FastAPI main application.
Entry point for the LLM chat backend with story mode support.
"""
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import uvicorn

from app.database import init_db, close_db
from app.config import config
from app.routes import chat_router, ingest_router


# Lifespan event handler
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan event handler for startup and shutdown events.
    """
    # Startup
    print("\n" + "="*60)
    print("🚀 Starting LLM Chat Backend with Story Mode")
    print("="*60)

    try:
        # Validate configuration
        config.validate()
        config.display_config()

        # Initialize database
        init_db()

        print("✅ Application started successfully!")
        print("📝 API Documentation available at: http://localhost:8000/docs")
        print("="*60 + "\n")

    except Exception as e:
        print(f"❌ Failed to start application: {e}")
        raise

    yield

    # Shutdown
    print("\n" + "="*60)
    print("👋 Shutting down application...")
    close_db()
    print("✅ Shutdown complete")
    print("="*60 + "\n")


# Create FastAPI app
app = FastAPI(
    title="LLM Chat Backend with Story Mode",
    description="""
    🤖 **AI-Powered Chat Application with Story Mode**

    A sophisticated chat application that supports two modes:
    - **General Mode**: Chat with an AI assistant about anything
    - **Story Mode**: Ask questions about an ingested storybook using RAG (Retrieval Augmented Generation)
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Global exception handler for unhandled errors.
    """
    print(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal server error occurred",
            "error": str(exc)
        }
    )


# Include routers
app.include_router(chat_router)
app.include_router(ingest_router)


# Root endpoint
@app.get("/", tags=["root"])
async def root():
    """
    🏠 **Root Endpoint**

    Welcome message and API information.
    """
    return {
        "message": "🤖 Welcome to LLM Chat Backend with Story Mode!",
        "version": "1.0.0",
        "documentation": {
            "swagger_ui": "/docs",
            "redoc": "/redoc"
        },
        "endpoints": {
            "chat": {
                "POST /api/chat": "Chat with the AI assistant",
                "GET /api/chat/history": "Get chat history",
                "DELETE /api/chat/history": "Clear chat history"
            },
            "ingest": {
                "POST /api/ingest": "Ingest story text",
                "POST /api/ingest/file": "Ingest story from file",
                "GET /api/story/stats": "Get story statistics",
                "DELETE /api/story": "Delete all story chunks"
            }
        },
        "modes": {
            "general": "General conversation mode",
            "story": "Story-based Q&A using vector search"
        }
    }


# Health check endpoint
@app.get("/health", tags=["health"])
async def health_check():
    """
    ❤️ **Health Check**

    Check if the API is running.
    """
    return {
        "status": "healthy",
        "service": "llm-chat-backend",
        "version": "1.0.0"
    }


# Main entry point
if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Enable auto-reload for development
        log_level="info"
    )
