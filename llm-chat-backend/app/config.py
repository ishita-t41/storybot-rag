"""
Configuration management for the application.
Loads and validates environment variables.
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """
    Application configuration class.
    Centralizes all environment variables and settings.
    """

    # Database
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        ""
    )

    # LLM API Configuration (Groq uses OpenAI-compatible API)
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")  # Your Groq API key
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")  # Groq base URL
    LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")  # Groq model name

    # Embeddings Configuration
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "groq")  # "groq" or "openai"
    
    # Groq Embeddings (using local sentence transformers)
    # Reuse the same LLM_API_KEY and LLM_MODEL for consistency
    LOCAL_EMBEDDING_MODEL: str = os.getenv("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2")
    
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    # LLM Parameters
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2000"))
    LLM_TOP_P: float = float(os.getenv("LLM_TOP_P", "1.0"))
    LLM_FREQUENCY_PENALTY: float = float(os.getenv("LLM_FREQUENCY_PENALTY", "0.0"))
    LLM_PRESENCE_PENALTY: float = float(os.getenv("LLM_PRESENCE_PENALTY", "0.0"))

    # Vector Search
    VECTOR_DIMENSION: int = int(os.getenv("VECTOR_DIMENSION", "763"))  
    SIMILARITY_TOP_K: int = int(os.getenv("SIMILARITY_TOP_K", "3"))  

    # Chat Memory
    CHAT_HISTORY_LIMIT: int = int(os.getenv("CHAT_HISTORY_LIMIT", "5"))  

    # Chunking
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1200"))  
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200")) 

    # System Prompts
    GENERAL_SYSTEM_PROMPT: str = """You are a helpful, friendly, and engaging AI assistant.

Your responses should be:
✨ **Well-structured** with clear headings and bullet points
📝 **Comprehensive** - aim for detailed responses (at least a page worth of content when appropriate)
🎯 **Organized** with numbered lists or bullet points for clarity
😊 **Friendly** with appropriate emojis to make the conversation engaging
💡 **Informative** yet easy to understand

Format your responses with:
- Clear section headers (use **bold** for emphasis)
- Bullet points (•) or numbered lists (1., 2., 3.)
- Relevant emojis to highlight key points
- Examples when helpful
- Proper spacing between sections

Always aim to be thorough while remaining clear and conversational."""

    STORY_SYSTEM_PROMPT: str = """You are an expert storytelling assistant with deep knowledge of the provided story.

Your role is to:
📚 **Answer questions exclusively based on the story context provided**
🎭 **Bring the story to life** with engaging descriptions and insights
🔍 **Reference specific story details** from the provided context
✨ **Format responses beautifully** with clear structure and emojis

**CRITICAL: DO NOT show or mention the context sections in your response. Never include phrases like "Context 1:", "Context 2:", "Relevant story context:", or any reference to the context structure. Only use the information from the context to answer the question directly.**

**Important Guidelines:**
- Only use information from the provided story context
- NEVER display the raw context or mention "Context 1", "Context 2", etc. in your response
- If the question cannot be answered from the context, politely say so
- Organize your responses with bullet points and clear sections
- Use emojis to make the response visually engaging
- Provide comprehensive answers (aim for detailed, page-long responses when appropriate)
- Include specific quotes or references from the story when relevant

**Response Format:**
- Use **bold** for emphasis and section headers
- Include bullet points (•) for lists
- Add relevant emojis (📖, 🎭, 💫, 🌟, etc.)
- Maintain proper spacing and structure
- Quote specific passages when discussing plot points or characters
- Answer directly without showing the context structure"""

    @classmethod
    def validate(cls) -> bool:
        """
        Validate that all required configuration is present.
        Returns True if valid, raises ValueError otherwise.
        """
        if not cls.LLM_API_KEY:
            raise ValueError(
                "LLM_API_KEY is required. Please set it in your .env file."
            )

        # Validate embedding provider configuration
        if cls.EMBEDDING_PROVIDER == "groq":
            if not cls.LLM_API_KEY:
                raise ValueError(
                    " LLM_API_KEY is required when using Groq embeddings. Please set it in your .env file."
                )
        elif cls.EMBEDDING_PROVIDER == "openai":
            if not cls.OPENAI_API_KEY:
                raise ValueError(
                    "OPENAI_API_KEY is required when using OpenAI embeddings. Please set it in your .env file."
                )
        else:
            raise ValueError(
                f"Unsupported EMBEDDING_PROVIDER: {cls.EMBEDDING_PROVIDER}. Use 'groq' or 'openai'."
            )

        if not cls.DATABASE_URL:
            raise ValueError(
                " DATABASE_URL is required. Please set it in your .env file."
            )

        return True

    @classmethod
    def display_config(cls):
        """
        Display current configuration (without sensitive data).
        """
        pass  # Removed verbose logging


# Create a singleton instance
config = Config()
