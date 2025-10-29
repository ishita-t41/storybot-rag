"""
Chat service for managing conversations with memory and context.
Orchestrates LLM, embeddings, and vector search services.
"""
from typing import List, Dict, Optional
from sqlalchemy.orm import Session

from app.models import ChatHistory
from app.services.llm_service import llm_service
from app.services.embedding_service import embedding_service
from app.services.vector_service import vector_search_service
from app.utils.text_utils import format_story_context
from app.config import config


class ChatService:
    def __init__(self):
        """Initialize the chat service with dependent services."""
        self.llm_service = llm_service
        self.embedding_service = embedding_service
        self.vector_service = vector_search_service
        self.history_limit = config.CHAT_HISTORY_LIMIT

    def process_message(
        self,
        db: Session,
        user_message: str,
        mode: str = "general",
        use_history: bool = False
    ) -> Dict[str, any]:
        """
        Process a user message and generate a response.

        Args:
            db: Database session
            user_message: The user's input message
            mode: Chat mode ('general' or 'story')
            use_history: Whether to include chat history in context

        Returns:
            Dictionary with bot_reply, mode, and metadata
        """
        try:
            # Initialize context
            context = None
            chat_history = None
            retrieved_chunks = []

            # Get chat history if enabled
            if use_history:
                chat_history = self._get_recent_chat_history(db, mode)

            # For story mode, retrieve relevant story chunks
            if mode == "story":
                retrieved_chunks = self._retrieve_story_context(db, user_message)
                if retrieved_chunks:
                    # Format chunks for context
                    chunk_texts = [chunk.chunk_text for chunk, score in retrieved_chunks]
                    context = format_story_context(chunk_texts)

            # Generate response using LLM
            bot_reply = self.llm_service.generate_response(
                user_message=user_message,
                mode=mode,
                context=context,
                chat_history=chat_history
            )

            # Save the conversation to database only for general mode
            # Story mode conversations are not stored in chat history
            chat_message = None
            if mode == "general":
                # Generate embedding for the user message
                embedding = self.embedding_service.generate_embedding(user_message)
                
                chat_message = ChatHistory(
                    user_msg=user_message,
                    bot_reply=bot_reply,
                    mode=mode,
                    embedding=embedding
                )
                db.add(chat_message)
                db.commit()
                db.refresh(chat_message)

            # Prepare response metadata
            metadata = {
                "message_id": chat_message.id if chat_message else None,
                "mode": mode,
                "used_history": use_history,
                "history_count": len(chat_history) if chat_history else 0,
                "timestamp": chat_message.created_at.isoformat() if chat_message else None
            }

            if mode == "story":
                metadata["retrieved_chunks"] = len(retrieved_chunks)
                metadata["chunks_similarity_scores"] = [
                    round(score, 3) for chunk, score in retrieved_chunks
                ]

            return {
                "bot_reply": bot_reply,
                "metadata": metadata
            }

        except Exception as e:
            print(f" Error processing message: {e}")
            raise

    def _get_recent_chat_history(
        self,
        db: Session,
        mode: Optional[str] = None
    ) -> List[Dict[str, str]]:
        try:
            # Build query
            query = db.query(ChatHistory).order_by(ChatHistory.created_at.desc())

            # Filter by mode if specified
            if mode:
                query = query.filter(ChatHistory.mode == mode)

            # Get last N messages
            recent_messages = query.limit(self.history_limit).all()

            # Reverse to chronological order
            recent_messages.reverse()

            # Convert to dict format
            history = [
                {
                    "user_msg": msg.user_msg,
                    "bot_reply": msg.bot_reply
                }
                for msg in recent_messages
            ]

            return history

        except Exception as e:
            print(f"Error retrieving chat history: {e}")
            return []

    def _retrieve_story_context(
        self,
        db: Session,
        query: str,
        top_k: Optional[int] = None
    ) -> List[tuple]:
        """
        Retrieve relevant story chunks for a query.

        Args:
            db: Database session
            query: User's question
            top_k: Number of chunks to retrieve

        Returns:
            List of (StoryChunk, similarity_score) tuples
        """
        try:
            k = top_k if top_k is not None else config.SIMILARITY_TOP_K
            query_lower = query.lower()

            # Check if query is about metadata (title, author, etc.)
            # These queries typically need the first chunks which contain publication info
            metadata_keywords = [
                'title', 'author', 'book', 'story name', 'called', 'name of',
                'what is this story', 'what story', 'which story', 'what book',
                'published', 'publication', 'written by', 'who wrote'
            ]
            is_metadata_query = any(keyword in query_lower for keyword in metadata_keywords)

            # Check if query is about the ending/conclusion
            ending_keywords = [
                'ending', 'end', 'last chapter', 'conclusion', 'finale', 'how does it end',
                'final chapter', 'concludes', 'finished', 'last part', 'epilogue',
                'what happens at the end', 'how it ends', 'story end'
            ]
            is_ending_query = any(keyword in query_lower for keyword in ending_keywords)

            # Check if query is about the beginning/start
            beginning_keywords = [
                'beginning', 'start', 'first chapter', 'opening', 'how does it start',
                'starts with', 'begins', 'initial', 'first part', 'prologue',
                'what happens at the beginning', 'how it starts', 'story start'
            ]
            is_beginning_query = any(keyword in query_lower for keyword in beginning_keywords)

            from app.models import StoryChunk

            if is_metadata_query:
                # For metadata queries, retrieve the first few chunks which typically contain
                # title, author, and publication information
                first_chunks = db.query(StoryChunk).order_by(StoryChunk.id).limit(k).all()
                chunks_with_scores = [(chunk, 1.0) for chunk in first_chunks]
            elif is_ending_query:
                # For ending queries, retrieve the last N chunks (excluding Project Gutenberg boilerplate)
                # Get total chunk count first
                total_chunks = db.query(StoryChunk).count()
                
                # Skip the last few chunks which might contain Project Gutenberg boilerplate
                # and retrieve chunks from the actual story ending
                skip_last = min(10, total_chunks // 20)  # Skip last 10 chunks or 5% of total, whichever is smaller
                ending_start = max(1, total_chunks - k - skip_last)
                ending_end = total_chunks - skip_last
                
                ending_chunks = db.query(StoryChunk).filter(
                    StoryChunk.id >= ending_start,
                    StoryChunk.id <= ending_end
                ).order_by(StoryChunk.id).limit(k).all()
                
                chunks_with_scores = [(chunk, 1.0) for chunk in ending_chunks]
            elif is_beginning_query:
                # For beginning queries, retrieve the first N chunks after skipping title page/metadata
                # Skip the first few chunks which might contain just title/publication info
                skip_first = min(3, k // 2)  # Skip first 3 chunks or half of k, whichever is smaller
                
                beginning_chunks = db.query(StoryChunk).filter(
                    StoryChunk.id > skip_first
                ).order_by(StoryChunk.id).limit(k).all()
                
                chunks_with_scores = [(chunk, 1.0) for chunk in beginning_chunks]
            else:
                # For content queries, use vector similarity search
                chunks_with_scores = self.vector_service.search_similar_story_chunks(
                    db=db,
                    query=query,
                    top_k=k,
                    similarity_threshold=0.3  # Minimum similarity threshold (lower = more permissive)
                )

            return chunks_with_scores

        except Exception as e:
            print(f"Error retrieving story context: {e}")
            return []

    def get_chat_history(
        self,
        db: Session,
        limit: int = 20,
        mode: Optional[str] = None
    ) -> List[Dict[str, any]]:
        try:
            query = db.query(ChatHistory).order_by(ChatHistory.created_at.desc())

            if mode:
                query = query.filter(ChatHistory.mode == mode)

            messages = query.limit(limit).all()
            messages.reverse()

            return [
                {
                    "id": msg.id,
                    "user_msg": msg.user_msg,
                    "bot_reply": msg.bot_reply,
                    "mode": msg.mode,
                    "timestamp": msg.created_at.isoformat()
                }
                for msg in messages
            ]

        except Exception as e:
            print(f" Error getting chat history: {e}")
            return []

    def clear_chat_history(self, db: Session, mode: Optional[str] = None) -> int:
        try:
            query = db.query(ChatHistory)

            if mode:
                query = query.filter(ChatHistory.mode == mode)

            count = query.count()
            query.delete()
            db.commit()

            print(f"🗑️  Cleared {count} chat messages")
            return count

        except Exception as e:
            db.rollback()
            print(f" Error clearing chat history: {e}")
            raise


chat_service = ChatService()
