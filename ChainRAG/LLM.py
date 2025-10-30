import sys
import os
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import logging

# Add parent directory to path to import llm_provider
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm_provider import get_llm_provider

# Disable httpx logging
logging.getLogger("httpx").setLevel(logging.WARNING)

# Initialize Gemini provider globally
_gemini_provider = None

# Global counters for model calls
_model_call_counters = {
    'gemini_llm_calls': 0,
    'bge_m3_embedding_calls': 0,
    'bge_m3_texts_embedded': 0,
}

def get_model_call_stats():
    """Get current model call statistics."""
    return _model_call_counters.copy()

def reset_model_call_stats():
    """Reset all model call counters to zero."""
    global _model_call_counters
    _model_call_counters = {
        'gemini_llm_calls': 0,
        'bge_m3_embedding_calls': 0,
        'bge_m3_texts_embedded': 0,
    }

def _get_gemini_provider(api_key=None):
    """Get or initialize the global Gemini provider."""
    global _gemini_provider
    if _gemini_provider is None:
        _gemini_provider = get_llm_provider(
            provider_type="gemini",
            model_name="gemini-2.5-flash-lite",
            api_key=api_key
        )
    return _gemini_provider

RETRY_EXCEPTIONS = (Exception,)  # Retry on any exception

def retry_on_exception(func):
    return retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type(RETRY_EXCEPTIONS),
        reraise=True
    )(func)

def clean_text(text: str) -> str:
    """Clean non-ASCII characters from text"""
    # Replace common special quotes and punctuation
    replacements = {
        '"': '"',
        '"': '"',
        ''': "'",
        ''': "'",
        '–': '-',
        '—': '-',
        '…': '...',
        '•': '*',
        '°': ' degrees ',
        '×': 'x',
        '÷': '/',
        '≠': '!=',
        '≤': '<=',
        '≥': '>=',
        '±': '+/-',
        '∞': 'infinity',
        '′': "'",
        '″': '"',
        '€': 'EUR',
        '£': 'GBP',
        '¥': 'JPY',
        '©': '(c)',
        '®': '(R)',
        '™': '(TM)',
    }

    # Apply replacements
    for old, new in replacements.items():
        text = text.replace(old, new)

    # Remove remaining non-ASCII characters
    cleaned_text = ''.join(char if ord(char) < 128 else ' ' for char in text)

    # Clean extra spaces
    cleaned_text = ' '.join(cleaned_text.split())

    return cleaned_text

@retry_on_exception
def custom_embedding(texts, api_key):
    """
    Generate embeddings using BGE-M3 model (compatible with ChainRAG's cached embeddings).

    This uses the same embedding model as the original ChainRAG implementation
    to ensure compatibility with cached embeddings (1024 dimensions).
    """
    from FlagEmbedding import BGEM3FlagModel
    import numpy as np

    # Initialize BGE-M3 model (same as original ChainRAG)
    # This will be cached globally after first call
    global _bge_model
    if '_bge_model' not in globals():
        _bge_model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)

    # Clean and check input text
    cleaned_texts = []
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            text = str(text)
        # Clean text
        cleaned_text = clean_text(text)
        cleaned_texts.append(cleaned_text)

    try:
        # Track embedding calls
        global _model_call_counters
        _model_call_counters['bge_m3_embedding_calls'] += 1
        _model_call_counters['bge_m3_texts_embedded'] += len(cleaned_texts)

        # Use BGE-M3 for embeddings (same as original ChainRAG)
        embeddings_output = _bge_model.encode(
            cleaned_texts,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False
        )
        embeddings = np.array(embeddings_output['dense_vecs'])
        return embeddings.tolist()
    except Exception as e:
        print(f"Error generating embeddings: {str(e)}")
        # Fallback: return zero embeddings
        embedding_dim = 1024  # BGE-M3 dimension
        return [[0.0] * embedding_dim for _ in cleaned_texts]

@retry_on_exception
def custom_llm(prompt, api_key):
    """
    Generate text using Gemini via the llm_provider.
    """
    # Track Gemini LLM calls
    global _model_call_counters
    _model_call_counters['gemini_llm_calls'] += 1

    provider = _get_gemini_provider(api_key)

    if isinstance(prompt, dict):
        formatted_prompt = prompt.get("text", "")
    elif isinstance(prompt, str):
        formatted_prompt = prompt
    else:
        formatted_prompt = str(prompt)

    # Validate prompt is not empty
    if not formatted_prompt or formatted_prompt.strip() == "":
        error_msg = "Error: Empty prompt provided to custom_llm"
        print(f"❌ {error_msg}")
        return error_msg

    # Use Gemini's generate method with higher token limit for complex reasoning
    response = provider.generate(
        formatted_prompt,
        max_tokens=5000,  # Increased from 100 for better responses
        temperature=0.2
    )

    # Validate response is not empty
    if response is None:
        error_msg = "Error: Gemini returned None"
        print(f"❌ {error_msg}")
        return error_msg

    # Handle dict response (with thought) or string response
    if isinstance(response, dict):
        # Response has thought process
        text = response.get('text', '').strip()
        if not text or text == "":
            error_msg = "Error: Gemini returned empty text"
            print(f"❌ {error_msg}")
            # Don't return error message, let retry mechanism handle it
            raise Exception(error_msg)
        # Return the dict as-is so calling code can access thought
        return response
    elif isinstance(response, str):
        response = response.strip()
        if not response or response == "":
            error_msg = "Error: Gemini returned empty string"
            print(f"❌ {error_msg}")
            # Don't return error message, let retry mechanism handle it
            raise Exception(error_msg)
        return response
    else:
        # Unknown response type
        return response

class CustomEmbeddings:
    """
    Custom embeddings class compatible with LangChain interface.
    Uses sentence-transformers for efficient embedding generation.
    """
    def __init__(self, api_key):
        self.api_key = api_key

    def embed_documents(self, texts):
        return custom_embedding(texts, self.api_key)

    def embed_query(self, text):
        return self.embed_documents([text])[0]

    def __call__(self, text):
        if isinstance(text, str):
            return self.embed_query(text)
        elif isinstance(text, list):
            return self.embed_documents(text)
        else:
            raise ValueError("Input must be a string or a list of strings")
