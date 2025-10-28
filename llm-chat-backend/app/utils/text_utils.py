"""
Utility functions for text processing and chunking.
Includes functions for splitting text, formatting responses, etc.
"""
from typing import List, Dict
import re


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """
    Split text into overlapping chunks for better context preservation.

    Args:
        text: The input text to chunk
        chunk_size: Maximum size of each chunk in characters
        overlap: Number of characters to overlap between chunks

    Returns:
        List of text chunks
    """
    if not text or len(text) == 0:
        return []

    # Clean the text
    text = text.strip()

    # If text is smaller than chunk size, return as single chunk
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        # Calculate end position
        end = start + chunk_size

        # If this is not the last chunk, try to break at a sentence boundary
        if end < len(text):
            # Look for sentence endings (., !, ?) within the last 100 characters
            search_start = max(start, end - 100)
            search_text = text[search_start:end]

            # Find the last sentence ending
            sentence_endings = [m.end() for m in re.finditer(r'[.!?]\s+', search_text)]

            if sentence_endings:
                # Adjust end to the last sentence ending
                end = search_start + sentence_endings[-1]
            else:
                # If no sentence ending found, try to break at a word boundary
                while end > start and not text[end].isspace():
                    end -= 1

        # Extract chunk
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move start position (with overlap)
        start = end - overlap if end < len(text) else end

        # Prevent infinite loop
        if start <= chunks[-1:] and start < len(text):
            start = end

    return chunks


def clean_text(text: str) -> str:
    """
    Clean and normalize text.

    Args:
        text: Input text to clean

    Returns:
        Cleaned text
    """
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)

    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?;:()\-\'"]+', '', text)

    return text.strip()


def format_chat_history(messages: List[Dict[str, str]]) -> str:
    """
    Format chat history into a readable string for the LLM context.

    Args:
        messages: List of message dictionaries with 'user_msg' and 'bot_reply'

    Returns:
        Formatted string of chat history
    """
    if not messages:
        return ""

    formatted = "Previous conversation:\n\n"

    for i, msg in enumerate(messages, 1):
        formatted += f"User: {msg['user_msg']}\n"
        formatted += f"Assistant: {msg['bot_reply']}\n\n"

    return formatted


def format_story_context(chunks: List[str]) -> str:
    """
    Format retrieved story chunks into a context string for the LLM.

    Args:
        chunks: List of story text chunks

    Returns:
        Formatted context string
    """
    if not chunks:
        return ""

    context = "📚 **Relevant Story Context:**\n\n"

    for i, chunk in enumerate(chunks, 1):
        context += f"**Context {i}:**\n{chunk}\n\n"

    context += "---\n\n"

    return context


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length.

    Args:
        text: Text to truncate
        max_length: Maximum length
        suffix: Suffix to add when truncated

    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text

    return text[:max_length - len(suffix)] + suffix


def extract_metadata_from_chunk(chunk: str, chunk_index: int) -> Dict[str, any]:
    """
    Extract metadata from a story chunk (can be extended based on needs).

    Args:
        chunk: The text chunk
        chunk_index: Index of the chunk

    Returns:
        Dictionary with metadata
    """
    import json

    metadata = {
        "chunk_index": chunk_index,
        "length": len(chunk),
        "word_count": len(chunk.split()),
        "has_dialogue": '"' in chunk or "'" in chunk,
    }

    return metadata


def combine_query_with_context(query: str, context: str, mode: str = "story") -> str:
    """
    Combine user query with retrieved context for LLM processing.

    Args:
        query: User's question
        context: Retrieved context (story chunks or chat history)
        mode: Chat mode ('general' or 'story')

    Returns:
        Combined prompt string
    """
    if mode == "story":
        prompt = f"{context}\n**User Question:** {query}\n\n"
        prompt += "Please answer the question based on the story context provided above."
    else:
        prompt = f"{context}\n**User:** {query}"

    return prompt
