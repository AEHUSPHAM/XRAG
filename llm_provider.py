import torch
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from abc import ABC, abstractmethod
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def generate(self, prompt, max_tokens=100, temperature=0.3):
        """Generate text from a prompt."""
        pass

    @abstractmethod
    def chat(self, messages, max_tokens=100, temperature=0.3):
        """Generate text from chat messages."""
        pass


class QwenProvider(LLMProvider):
    """Qwen LLM provider."""

    def __init__(self, model_name="Qwen/Qwen3-4B-Thinking-2507"):
        print(f"Loading Qwen model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        print(f"Qwen model loaded successfully.")

    def generate(self, prompt, max_tokens=100, temperature=0.3):
        """Generate text from a prompt."""
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, max_tokens, temperature)

    def chat(self, messages, max_tokens=100, temperature=0.3):
        """Generate text from chat messages."""
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature
        )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract just the assistant's response
        if text in response:
            response = response[len(text):].strip()

        return response


class GeminiProvider(LLMProvider):
    """Google Gemini LLM provider using the official genai SDK."""

    def __init__(self, model_name="gemini-2.5-flash", api_key=None):
        try:
            from google import genai
            self.genai = genai
        except ImportError:
            raise ImportError("Please install google-genai: pip install google-genai")

        print(f"Initializing Gemini model: {model_name}...")

        # Load API key from environment if not provided
        if api_key is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if api_key is None:
                raise ValueError("GEMINI_API_KEY not found in environment variables or .env file")

        # Set API key in environment for genai.Client()
        os.environ["GOOGLE_API_KEY"] = api_key

        # Initialize the client
        self.client = self.genai.Client(api_key=api_key)
        self.model_name = model_name
        print(f"Gemini model initialized successfully.")

    def generate(self, prompt, max_tokens=2000, temperature=0.3):
        """Generate text from a prompt."""
        config = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config
            )
            print(response)
            # Check if response was truncated
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, 'finish_reason'):
                    finish_reason = str(candidate.finish_reason)
                    if 'MAX_TOKENS' in finish_reason:
                        print(f"Warning: Response truncated (MAX_TOKENS). Consider increasing max_tokens.")

                # Try to extract text from content parts
                if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts'):
                    parts = candidate.content.parts
                    if parts:
                        text_parts = []
                        for part in parts:
                            # Check for text attribute
                            if hasattr(part, 'text') and part.text:
                                text_parts.append(part.text)
                            # Check for thought attribute (Gemini 2.5 thinking mode)
                            elif hasattr(part, 'thought') and part.thought:
                                text_parts.append(part.thought)
                        if text_parts:
                            return ''.join(text_parts)

            # Fallback: try direct text access
            if hasattr(response, 'text') and response.text:
                return response.text

            # Debug: Print response structure
            print(f"Warning: Could not extract text from Gemini response.")
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                print(f"Candidate content: {candidate.content}")
                if hasattr(candidate.content, 'parts'):
                    print(f"Parts: {candidate.content.parts}")
                    for i, part in enumerate(candidate.content.parts):
                        print(f"  Part {i}: {dir(part)}")
            return ""

        except Exception as e:
            print(f"Error generating content: {e}")
            if 'response' in locals():
                print(f"Response object: {response}")
            return ""

    def chat(self, messages, max_tokens=1000, temperature=0.3):
        """Generate text from chat messages."""
        # Convert messages to a single prompt
        # The new SDK uses a simpler approach
        prompt = ""
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                prompt += f"{content}\n"
            elif role == "assistant":
                prompt += f"Assistant: {content}\n"

        return self.generate(prompt, max_tokens, temperature)


def get_llm_provider(provider_type="qwen", **kwargs):
    """
    Factory function to get an LLM provider.

    Args:
        provider_type: "qwen" or "gemini"
        **kwargs: Additional arguments for the provider (e.g., model_name, api_key)

    Returns:
        LLMProvider instance
    """
    if provider_type.lower() == "qwen":
        model_name = kwargs.get("model_name", "Qwen/Qwen3-4B-Thinking-2507")
        return QwenProvider(model_name=model_name)
    elif provider_type.lower() == "gemini":
        model_name = kwargs.get("model_name", "gemini-2.5-flash")
        api_key = kwargs.get("api_key", None)
        return GeminiProvider(model_name=model_name, api_key=api_key)
    else:
        raise ValueError(f"Unknown provider type: {provider_type}. Choose 'qwen' or 'gemini'.")
