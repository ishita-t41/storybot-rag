"""
LLM service for generating chat responses using Groq (OpenAI-compatible API).
Handles conversation generation with customizable parameters.
"""
from typing import List, Dict, Optional
from openai import OpenAI

from app.config import config


class LLMService:
    """
    Service for generating chat responses using Groq (OpenAI-compatible API).
    Supports both general chat and story-based conversations.
    """

    def __init__(self):
        """Initialize the LLM service with Groq (OpenAI-compatible API)."""
        if not config.LLM_API_KEY:
            raise ValueError("LLM_API_KEY is not set in configuration")

        self.client = OpenAI(
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL
        )
        self.model = config.LLM_MODEL
        self.temperature = config.LLM_TEMPERATURE
        self.max_tokens = config.LLM_MAX_TOKENS
        self.top_p = config.LLM_TOP_P
        self.frequency_penalty = config.LLM_FREQUENCY_PENALTY
        self.presence_penalty = config.LLM_PRESENCE_PENALTY

    def generate_response(
        self,
        user_message: str,
        mode: str = "general",
        context: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate a response to a user message.

        Args:
            user_message: The user's input message
            mode: Chat mode ('general' or 'story')
            context: Additional context (e.g., story chunks, previous messages)
            chat_history: List of previous messages for conversation context
            temperature: Override default temperature (0-2, higher = more creative)
            max_tokens: Override default max tokens

        Returns:
            Generated response text

        Raises:
            Exception: If the API call fails
        """
        try:
            # Determine system prompt based on mode
            if mode == "story":
                system_prompt = config.STORY_SYSTEM_PROMPT
            else:
                system_prompt = config.GENERAL_SYSTEM_PROMPT

            # Build messages array
            messages = [
                {"role": "system", "content": system_prompt}
            ]

            # Add chat history if provided
            if chat_history:
                for msg in chat_history:
                    messages.append({"role": "user", "content": msg.get("user_msg", "")})
                    messages.append({"role": "assistant", "content": msg.get("bot_reply", "")})

            # Add context if provided (for story mode)
            if context:
                messages.append({
                    "role": "system",
                    "content": f"Additional context:\n{context}"
                })

            # Add current user message
            messages.append({"role": "user", "content": user_message})

            # Use provided parameters or defaults
            temp = temperature if temperature is not None else self.temperature
            tokens = max_tokens if max_tokens is not None else self.max_tokens

            # Call Groq API (OpenAI-compatible)
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temp,
                max_tokens=tokens,
                top_p=self.top_p,
                frequency_penalty=self.frequency_penalty,
                presence_penalty=self.presence_penalty,
            )

            # Extract response text
            bot_reply = response.choices[0].message.content

            return bot_reply

        except Exception as e:
            print(f"❌ Error generating LLM response: {e}")
            raise

    def generate_streaming_response(
        self,
        user_message: str,
        mode: str = "general",
        context: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ):
        """
        Generate a streaming response (yields chunks as they arrive).

        Args:
            user_message: The user's input message
            mode: Chat mode ('general' or 'story')
            context: Additional context
            chat_history: List of previous messages

        Yields:
            Response chunks as they arrive

        Raises:
            Exception: If the API call fails
        """
        try:
            # Determine system prompt based on mode
            if mode == "story":
                system_prompt = config.STORY_SYSTEM_PROMPT
            else:
                system_prompt = config.GENERAL_SYSTEM_PROMPT

            # Build messages array
            messages = [
                {"role": "system", "content": system_prompt}
            ]

            # Add chat history if provided
            if chat_history:
                for msg in chat_history:
                    messages.append({"role": "user", "content": msg.get("user_msg", "")})
                    messages.append({"role": "assistant", "content": msg.get("bot_reply", "")})

            # Add context if provided
            if context:
                messages.append({
                    "role": "system",
                    "content": f"Additional context:\n{context}"
                })

            # Add current user message
            messages.append({"role": "user", "content": user_message})

            # Call Groq API with streaming (OpenAI-compatible)
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=self.top_p,
                frequency_penalty=self.frequency_penalty,
                presence_penalty=self.presence_penalty,
                stream=True,
            )

            # Yield chunks
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            print(f"❌ Error generating streaming response: {e}")
            raise

    def count_tokens_estimate(self, text: str) -> int:
        """
        Estimate token count for a text string.
        This is a rough estimate (actual tokenization may differ).

        Args:
            text: Input text

        Returns:
            Estimated token count
        """
        # Rough estimate: ~4 characters per token on average
        return len(text) // 4


# Create a singleton instance
llm_service = LLMService()
