"""
Embedding service for generating text embeddings using Groq or OpenAI.
Handles both individual text and batch embedding generation.
"""
from typing import List
from openai import OpenAI
import numpy as np
from groq import Groq
from sentence_transformers import SentenceTransformer

from app.config import config


class EmbeddingService:
  
    def __init__(self):
        self.embedding_provider = config.EMBEDDING_PROVIDER
        self.dimension = config.VECTOR_DIMENSION
        
        if self.embedding_provider == "groq":
            if not config.LLM_API_KEY:
                raise ValueError("LLM_API_KEY is not set in configuration")
            self.groq_client = Groq(api_key=config.LLM_API_KEY)
            self.model = config.LLM_MODEL
            # Initialize local sentence transformer for actual embedding generation
            self.sentence_transformer = SentenceTransformer(config.LOCAL_EMBEDDING_MODEL)
        elif self.embedding_provider == "openai":
            if not config.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY is not set in configuration")
            self.openai_client = OpenAI(api_key=config.OPENAI_API_KEY)
            self.model = config.EMBEDDING_MODEL
        else:
            raise ValueError(f"Unsupported embedding provider: {self.embedding_provider}")

    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text string.

        Args:
            text: Input text to embed

        Returns:
            List of floats representing the embedding vector

        Raises:
            Exception: If the API call fails
        """
        try:
            # Clean the text
            text = text.replace("\n", " ").strip()

            if not text:
                raise ValueError("Cannot generate embedding for empty text")

            if self.embedding_provider == "groq":
                return self._generate_groq_embedding(text)
            elif self.embedding_provider == "openai":
                return self._generate_openai_embedding(text)
            else:
                raise ValueError(f"Unsupported embedding provider: {self.embedding_provider}")

        except Exception as e:
            print(f" Error generating embedding: {e}")
            raise

    def _generate_groq_embedding(self, text: str) -> List[float]:
        """
        Generate embedding using Groq with local sentence transformer.
        Since Groq doesn't have a dedicated embedding API, we use local models.
        """
        try:
            # Use local sentence transformer for embedding generation
            embedding = self.sentence_transformer.encode(text, convert_to_tensor=False)
            
            # Convert to list and ensure proper dimension
            embedding_list = embedding.tolist() if hasattr(embedding, 'tolist') else list(embedding)
            
            # Normalize the embedding
            embedding_array = np.array(embedding_list)
            norm = np.linalg.norm(embedding_array)
            if norm > 0:
                embedding_array = embedding_array / norm
            
            # Ensure exact dimension match (truncate or pad to 763 dimensions)
            if len(embedding_array) > self.dimension:
                embedding_array = embedding_array[:self.dimension]
            elif len(embedding_array) < self.dimension:
                padding = np.zeros(self.dimension - len(embedding_array))
                embedding_array = np.concatenate([embedding_array, padding])
            
            return embedding_array.tolist()

        except Exception as e:
            print(f"Error generating Groq embedding: {e}")
            raise

    def _generate_openai_embedding(self, text: str) -> List[float]:
        """
        Generate embedding using OpenAI API.
        """
        try:
            # Call OpenAI API
            response = self.openai_client.embeddings.create(
                model=self.model,
                input=text,
                encoding_format="float"
            )

            # Extract embedding
            embedding = response.data[0].embedding
            return embedding

        except Exception as e:
            print(f"❌ Error generating OpenAI embedding: {e}")
            raise

    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in a single API call.
        More efficient than calling generate_embedding multiple times.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors

        Raises:
            Exception: If the API call fails
        """
        try:
            if not texts:
                return []

            # Clean the texts
            cleaned_texts = [text.replace("\n", " ").strip() for text in texts]

            # Filter out empty texts
            non_empty_texts = [text for text in cleaned_texts if text]

            if not non_empty_texts:
                raise ValueError("Cannot generate embeddings for empty texts")

            if self.embedding_provider == "groq":
                return self._generate_groq_embeddings_batch(non_empty_texts)
            elif self.embedding_provider == "openai":
                return self._generate_openai_embeddings_batch(non_empty_texts)
            else:
                raise ValueError(f"Unsupported embedding provider: {self.embedding_provider}")

        except Exception as e:
            print(f"Error generating batch embeddings: {e}")
            raise

    def _generate_groq_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate batch embeddings using Groq with local sentence transformer.
        """
        try:
            # Use local sentence transformer for batch embedding generation
            embeddings = self.sentence_transformer.encode(texts, convert_to_tensor=False)
            
            # Convert to list format and normalize
            embeddings_list = []
            for embedding in embeddings:
                embedding_list = embedding.tolist() if hasattr(embedding, 'tolist') else list(embedding)
                
                # Normalize the embedding
                embedding_array = np.array(embedding_list)
                norm = np.linalg.norm(embedding_array)
                if norm > 0:
                    embedding_array = embedding_array / norm
                
                # Ensure exact dimension match (truncate or pad to 763 dimensions)
                if len(embedding_array) > self.dimension:
                    embedding_array = embedding_array[:self.dimension]
                elif len(embedding_array) < self.dimension:
                    padding = np.zeros(self.dimension - len(embedding_array))
                    embedding_array = np.concatenate([embedding_array, padding])
                
                embeddings_list.append(embedding_array.tolist())
            
            return embeddings_list

        except Exception as e:
            print(f" Error generating Groq batch embeddings: {e}")
            raise

    def _generate_openai_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate batch embeddings using OpenAI API.
        """
        try:
            # Call OpenAI API with batch
            response = self.openai_client.embeddings.create(
                model=self.model,
                input=texts,
                encoding_format="float"
            )

            # Extract embeddings in order
            embeddings = [item.embedding for item in response.data]
            return embeddings

        except Exception as e:
            print(f" Error generating OpenAI batch embeddings: {e}")
            raise

    def cosine_similarity(
        self,
        embedding1: List[float],
        embedding2: List[float]
    ) -> float:
        """
        Calculate cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Similarity score between -1 and 1 (higher is more similar)
        """
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)

            # Calculate cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)

            if norm1 == 0 or norm2 == 0:
                return 0.0

            similarity = dot_product / (norm1 * norm2)

            return float(similarity)

        except Exception as e:
            print(f"❌ Error calculating cosine similarity: {e}")
            return 0.0


# Create a singleton instance
embedding_service = EmbeddingService()
