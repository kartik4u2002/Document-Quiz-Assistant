"""
LLM factory module.
Provides the LLM via HuggingFace Inference API using InferenceClient.
"""

from huggingface_hub import InferenceClient

from backend.config import settings

_client_instance = None


def _get_client() -> InferenceClient:
    """Get or create a singleton InferenceClient instance."""
    global _client_instance
    if _client_instance is None:
        _client_instance = InferenceClient(
            api_key=settings.HF_API_TOKEN,
        )
    return _client_instance


def call_llm(prompt: str, max_tokens: int = 2048) -> str:
    """
    Call the LLM with a prompt and return the response text.

    Args:
        prompt: The text prompt to send to the LLM.
        max_tokens: Maximum number of tokens to generate.

    Returns:
        The generated text response.
    """
    client = _get_client()

    response = client.chat_completion(
        model=settings.GRANITE_MODEL_ID,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.3,
        top_p=0.9,
    )

    return response.choices[0].message.content.strip()
