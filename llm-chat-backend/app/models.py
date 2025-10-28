"""
Database models for the chat application.
"""
from sqlalchemy import Column, Integer, String, Text, TIMESTAMP, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.declarative import declarative_base
from pgvector.sqlalchemy import Vector
import os

# Create Base for SQLAlchemy models
Base = declarative_base()

VECTOR_DIM = int(os.getenv("VECTOR_DIM", 763))

class ChatHistory(Base):
    """
    Stores all chat messages with embeddings for semantic search.
    Matches existing chat_history table in database.
    """
    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, index=True)
    user_msg = Column(Text)
    bot_reply = Column(Text)
    embedding = Column(Vector(VECTOR_DIM))
    mode = Column(String(20))
    created_at = Column(TIMESTAMP, server_default=func.now())

    def __repr__(self):
        return f"<ChatHistory(id={self.id}, mode={self.mode}, created_at={self.created_at})>"


class StoryChunk(Base):
    """
    Stores story text chunks with their embeddings for RAG.
    Matches existing story_chunks table in database.
    """
    __tablename__ = "story_chunks"

    id = Column(Integer, primary_key=True, index=True)
    chunk_text = Column(Text)
    embedding = Column(Vector(VECTOR_DIM))
    chunk_metadata = Column(JSONB, name="metadata")

    def __repr__(self):
        return f"<StoryChunk(id={self.id}, length={len(self.chunk_text) if self.chunk_text else 0})>"
