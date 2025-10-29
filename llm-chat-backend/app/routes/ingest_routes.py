"""
Ingest routes for the FastAPI application.
Handles storybook ingestion and processing.
"""
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field
import io
from PyPDF2 import PdfReader

from app.database import get_db
from app.services.vector_service import vector_search_service
from app.utils.text_utils import chunk_text, extract_metadata_from_chunk
from app.config import config

router = APIRouter(prefix="/api", tags=["ingest"])


# Request/Response Models
class IngestTextRequest(BaseModel):
    """Request model for ingesting text."""
    text: str = Field(..., description="Story text to ingest", min_length=1)
    clear_existing: bool = Field(
        default=False,
        description="Whether to clear existing story chunks before ingesting"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Once upon a time in a magical kingdom...",
                "clear_existing": True
            }
        }


class IngestResponse(BaseModel):
    """Response model for ingest endpoint."""
    chunks_created: int = Field(..., description="Number of chunks created")
    total_characters: int = Field(..., description="Total characters processed")
    message: str = Field(..., description="Status message")

    class Config:
        json_schema_extra = {
            "example": {
                "chunks_created": 42,
                "total_characters": 50400,
                "message": "Successfully ingested story with 42 chunks"
            }
        }


class StoryStatsResponse(BaseModel):
    """Response model for story statistics."""
    total_chunks: int = Field(..., description="Total number of story chunks")
    total_characters: int = Field(..., description="Total characters in all chunks")
    average_chunk_size: float = Field(..., description="Average chunk size in characters")

    class Config:
        json_schema_extra = {
            "example": {
                "total_chunks": 42,
                "total_characters": 50400,
                "average_chunk_size": 1200.0
            }
        }


class DeleteStoryResponse(BaseModel):
    """Response model for deleting story chunks."""
    deleted_count: int = Field(..., description="Number of chunks deleted")
    message: str = Field(..., description="Status message")


# Endpoints
@router.post("/ingest", response_model=IngestResponse)
async def ingest_story(
    request: IngestTextRequest,
    db: Session = Depends(get_db)
):
    """
    📚 **Ingest Storybook Text**

    Process and index story text for semantic search.

    **Process:**
    1. Splits text into overlapping chunks (~1200 characters each)
    2. Generates embeddings for each chunk
    3. Stores chunks with embeddings in PostgreSQL + pgvector
    4. Enables semantic search for story-related questions

    **Parameters:**
    - `text`: The story text to ingest
    - `clear_existing`: If `true`, deletes existing story chunks first

    **Example Usage:**
    ```json
    {
      "text": "Chapter 1: The Beginning\\n\\nOnce upon a time...",
      "clear_existing": true
    }
    ```

    **Note:** This operation may take some time for large texts due to embedding generation.
    """
    try:
        # Clear existing chunks if requested
        if request.clear_existing:
            deleted_count = vector_search_service.delete_all_story_chunks(db)
            print(f"🗑️  Cleared {deleted_count} existing chunks")

        # Split text into chunks
        chunks = chunk_text(
            text=request.text,
            chunk_size=config.CHUNK_SIZE,
            overlap=config.CHUNK_OVERLAP
        )

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No valid chunks could be created from the provided text"
            )

        print(f" Created {len(chunks)} chunks from input text")

        # Prepare chunk data with metadata
        chunk_data = []
        for i, chunk_text_content in enumerate(chunks):
            metadata = extract_metadata_from_chunk(chunk_text_content, i)
            chunk_data.append({
                "chunk_text": chunk_text_content,
                "metadata": metadata  # Store as dict for JSONB
            })

        # Store chunks with embeddings in batch
        stored_chunks = vector_search_service.store_story_chunks_batch(
            db=db,
            chunks=chunk_data
        )

        total_characters = sum(len(chunk) for chunk in chunks)

        return IngestResponse(
            chunks_created=len(stored_chunks),
            total_characters=total_characters,
            message=f" Successfully ingested story with {len(stored_chunks)} chunks"
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f" Error in ingest endpoint: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while ingesting the story: {str(e)}"
        )


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_story_file(
    file: UploadFile = File(..., description="Text file containing the story"),
    clear_existing: bool = False,
    db: Session = Depends(get_db)
):
    """
    📄 **Ingest Storybook from File**

    Upload and index a story text file for semantic search.

    **Supported Formats:**
    - Plain text files (.txt)
    - PDF files (.pdf)
    - UTF-8 encoding recommended for text files

    **Parameters:**
    - `file`: The story file to upload
    - `clear_existing`: If `true`, deletes existing story chunks first

    **Example:**
    Upload a `.txt` or `.pdf` file via form-data with key `file`
    """
    try:
        # Read file content
        content = await file.read()

        # Determine file type and extract text
        text = None
        file_extension = file.filename.lower().split('.')[-1] if file.filename else ''

        if file_extension == 'pdf':
            # Process PDF file
            try:
                pdf_file = io.BytesIO(content)
                pdf_reader = PdfReader(pdf_file)

                # Extract text from all pages
                text_parts = []
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)

                text = '\n'.join(text_parts)

                if not text or len(text.strip()) == 0:
                    raise HTTPException(
                        status_code=400,
                        detail="PDF file contains no extractable text"
                    )

                print(f"📄 Extracted text from {len(pdf_reader.pages)} PDF pages")

            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unable to process PDF file: {str(e)}"
                )
        else:
            # Process as text file
            try:
                text = content.decode('utf-8')
            except UnicodeDecodeError:
                # Try other encodings
                try:
                    text = content.decode('latin-1')
                except Exception:
                    raise HTTPException(
                        status_code=400,
                        detail="Unable to decode file. Please ensure it's a valid text file with UTF-8 or Latin-1 encoding"
                    )

        if not text or len(text.strip()) == 0:
            raise HTTPException(
                status_code=400,
                detail="File is empty or contains no text"
            )

        # Use the same logic as text ingestion
        request = IngestTextRequest(text=text, clear_existing=clear_existing)
        return await ingest_story(request, db)

    except HTTPException:
        raise
    except Exception as e:
        print(f" Error in ingest_file endpoint: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while processing the file: {str(e)}"
        )


@router.get("/story/stats", response_model=StoryStatsResponse)
async def get_story_stats(db: Session = Depends(get_db)):
    """
    📊 **Get Story Statistics**

    Retrieve statistics about the ingested story.

    **Returns:**
    - Total number of chunks
    - Total characters across all chunks
    - Average chunk size
    """
    try:
        chunks = vector_search_service.get_all_story_chunks(db)

        if not chunks:
            return StoryStatsResponse(
                total_chunks=0,
                total_characters=0,
                average_chunk_size=0.0
            )

        total_chunks = len(chunks)
        total_characters = sum(len(chunk.chunk_text) for chunk in chunks)
        average_chunk_size = total_characters / total_chunks if total_chunks > 0 else 0

        return StoryStatsResponse(
            total_chunks=total_chunks,
            total_characters=total_characters,
            average_chunk_size=round(average_chunk_size, 2)
        )

    except Exception as e:
        print(f" Error in story_stats endpoint: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while retrieving story statistics: {str(e)}"
        )


@router.delete("/story", response_model=DeleteStoryResponse)
async def delete_story(db: Session = Depends(get_db)):
    """
    🗑️ **Delete All Story Chunks**

    Remove all ingested story chunks from the database.

    **Warning:** This action cannot be undone!
    """
    try:
        deleted_count = vector_search_service.delete_all_story_chunks(db)

        return DeleteStoryResponse(
            deleted_count=deleted_count,
            message=f"Successfully deleted {deleted_count} story chunks"
        )

    except Exception as e:
        print(f" Error in delete_story endpoint: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while deleting story chunks: {str(e)}"
        )
