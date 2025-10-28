"""
Database connection and session management.
Handles PostgreSQL connection with pgvector extension.
"""
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from contextlib import contextmanager
import os
from dotenv import load_dotenv

from app.models import Base

# Load environment variables
load_dotenv()

# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://user:pass@localhost:5432/chatdb")

# Create engine
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,  # Enable connection health checks
    echo=False,  # Set to True for SQL query logging
)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """
    Initialize the database:
    1. Enable pgvector extension
    2. Create all tables
    """
    try:
        # Enable pgvector extension
        with engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()

        # Create all tables
        Base.metadata.create_all(bind=engine)
        print("✅ Database initialized successfully with pgvector extension")

    except Exception as e:
        print(f"❌ Error initializing database: {e}")
        raise


def get_db() -> Session:
    """
    Dependency function to get database session.
    Used in FastAPI endpoints for dependency injection.

    Usage:
        @app.get("/endpoint")
        def endpoint(db: Session = Depends(get_db)):
            ...
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_session():
    """
    Context manager for database sessions.
    Use when you need a database session outside of FastAPI routes.

    Usage:
        with get_db_session() as db:
            db.query(Model).all()
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def close_db():
    """
    Close all database connections.
    Call this during application shutdown.
    """
    engine.dispose()
    print("🔌 Database connections closed")
