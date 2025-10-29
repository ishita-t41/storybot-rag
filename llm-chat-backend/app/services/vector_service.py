"""
Vector search service for semantic similarity search using pgvector.
Handles storing and retrieving embeddings from PostgreSQL.
"""
from typing import List, Dict, Optional, Tuple
from sqlalchemy.orm import Session
from sqlalchemy import text

from app.models import StoryChunk
from app.services.embedding_service import embedding_service
from app.config import config


class VectorSearchService:
    """
    Service for performing vector similarity search using pgvector.
    Supports semantic search over story chunks.
    """

    def __init__(self):
        """Initialize the vector search service."""
        self.embedding_service = embedding_service
        self.top_k = config.SIMILARITY_TOP_K

    def search_similar_story_chunks(
        self,
        db: Session,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: float = 0.0
    ) -> List[Tuple[StoryChunk, float]]:
        """
        Search for story chunks similar to the query using cosine similarity.

        Args:
            db: Database session
            query: Search query text
            top_k: Number of results to return (defaults to config.SIMILARITY_TOP_K)
            similarity_threshold: Minimum similarity score (0-1)

        Returns:
            List of (StoryChunk, similarity_score) tuples, ordered by similarity (highest first)
        """
        try:
            # Generate embedding for the query
            query_embedding = self.embedding_service.generate_embedding(query)

            # Use provided top_k or default
            k = top_k if top_k is not None else self.top_k

            # Perform vector similarity search using pgvector's cosine distance operator (<=>)
            # Note: cosine distance = 1 - cosine similarity
            # We convert it back to similarity for easier interpretation
            results = db.execute(
                text("""
                    SELECT
                        id,
                        chunk_text,
                        metadata,
                        1 - (embedding <=> :query_embedding) as similarity
                    FROM story_chunks
                    WHERE 1 - (embedding <=> :query_embedding) >= :threshold
                    ORDER BY embedding <=> :query_embedding
                    LIMIT :limit
                """),
                {
                    "query_embedding": str(query_embedding),
                    "threshold": similarity_threshold,
                    "limit": k
                }
            ).fetchall()

            # Convert results to StoryChunk objects with similarity scores
            chunks_with_scores = []
            for row in results:
                chunk = StoryChunk(
                    id=row[0],
                    chunk_text=row[1],
                    chunk_metadata=row[2]
                )
                similarity = float(row[3])
                chunks_with_scores.append((chunk, similarity))

            return chunks_with_scores

        except Exception as e:
            print(f"❌ Error searching similar story chunks: {e}")
            raise


    def store_story_chunk(
        self,
        db: Session,
        chunk_text: str,
        chunk_metadata: Optional[dict] = None
    ) -> StoryChunk:
        """
        Store a story chunk with its embedding in the database.

        Args:
            db: Database session
            chunk_text: The text content of the chunk
            chunk_metadata: Optional chunk_metadata as dict (stored as JSONB)

        Returns:
            Created StoryChunk object
        """
        try:
            # Generate embedding
            embedding = self.embedding_service.generate_embedding(chunk_text)

            # Create StoryChunk object
            chunk = StoryChunk(
                chunk_text=chunk_text,
                embedding=embedding,
                chunk_metadata=chunk_metadata
            )

            # Save to database
            db.add(chunk)
            db.commit()
            db.refresh(chunk)

            return chunk

        except Exception as e:
            db.rollback()
            print(f" Error storing story chunk: {e}")
            raise

    def store_story_chunks_batch(
        self,
        db: Session,
        chunks: List[Dict[str, any]]
    ) -> List[StoryChunk]:
        """
        Store multiple story chunks with embeddings in a batch.
        More efficient than storing one at a time.

        Args:
            db: Database session
            chunks: List of dictionaries with 'chunk_text' and optional 'chunk_metadata'

        Returns:
            List of created StoryChunk objects
        """
        try:
            # Extract all chunk texts
            chunk_texts = [chunk["chunk_text"] for chunk in chunks]

            # Generate embeddings in batch
            embeddings = self.embedding_service.generate_embeddings_batch(chunk_texts)

            # Create StoryChunk objects
            story_chunks = []
            for i, chunk_data in enumerate(chunks):
                chunk = StoryChunk(
                    chunk_text=chunk_data["chunk_text"],
                    embedding=embeddings[i],
                    chunk_metadata=chunk_data.get("chunk_metadata")
                )
                story_chunks.append(chunk)

            # Bulk insert
            db.bulk_save_objects(story_chunks)
            db.commit()

            print(f" Successfully stored {len(story_chunks)} story chunks")

            return story_chunks

        except Exception as e:
            db.rollback()
            print(f" Error storing story chunks batch: {e}")
            raise

    def get_all_story_chunks(self, db: Session) -> List[StoryChunk]:
        """
        Retrieve all story chunks from the database.

        Args:
            db: Database session

        Returns:
            List of StoryChunk objects
        """
        return db.query(StoryChunk).order_by(StoryChunk.id).all()

    def delete_all_story_chunks(self, db: Session) -> int:
        """
        Delete all story chunks from the database.

        Args:
            db: Database session

        Returns:
            Number of chunks deleted
        """
        try:
            deleted_count = db.query(StoryChunk).delete()
            db.commit()
            print(f"🗑️  Deleted {deleted_count} story chunks")
            return deleted_count
        except Exception as e:
            db.rollback()
            print(f"❌ Error deleting story chunks: {e}")
            raise


# Create a singleton instance
vector_search_service = VectorSearchService()
