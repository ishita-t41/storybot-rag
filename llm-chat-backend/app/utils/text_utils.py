"""
Utility functions for text processing and chunking.
Includes functions for splitting text, formatting responses, etc.
"""
from typing import List, Dict
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    if not text or len(text) == 0:
        return []

    # Clean the text
    text = text.strip()

    # If text is smaller than chunk_size, return as single chunk
    if len(text) <= chunk_size:
        return [text]

    # Initialize the RecursiveCharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        is_separator_regex=False,
        separators=[
            "\n\n",  # Split by paragraphs first
            "\n",    # Then by lines
            ". ",    # Then by sentences
            " ",     # Then by words
            "",      # Finally by characters if needed
        ]
    )

    # Split the text and return chunks
    chunks = text_splitter.split_text(text)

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
    This context is used internally by the LLM and should not be shown to users.

    Args:
        chunks: List of story text chunks

    Returns:
        Formatted context string for LLM processing
    """
    if not chunks:
        return ""

    context = "Relevant story context:\n\n"

    for i, chunk in enumerate(chunks, 1):
        context += f"Context {i}:\n{chunk}\n\n"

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
