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

    def __init__(self, model_name="gemini-2.5-flash-lite", api_key=None):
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
            # Validate prompt
            if not prompt or (isinstance(prompt, str) and not prompt.strip()):
                raise ValueError("Empty prompt provided to Gemini API")

            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config
            )

            # Check if response was truncated
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, 'finish_reason'):
                    finish_reason = str(candidate.finish_reason)
                    if 'MAX_TOKENS' in finish_reason:
                        print(f"Warning: Response truncated (MAX_TOKENS). Consider increasing max_tokens.")

                # Try to extract text and thought from content parts
                if hasattr(candidate, 'content') and candidate.content is not None:
                    if hasattr(candidate.content, 'parts'):
                        parts = candidate.content.parts
                        if parts is not None and len(parts) > 0:
                            text_parts = []
                            thought_parts = []
                            for part in parts:
                                if part is None:
                                    continue
                                # Check for thought attribute (Gemini 2.5 thinking mode)
                                if hasattr(part, 'thought') and part.thought:
                                    thought_parts.append(part.thought)
                                # Check for text attribute
                                if hasattr(part, 'text') and part.text:
                                    text_parts.append(part.text)

                            # Return combined response with metadata
                            if text_parts or thought_parts:
                                result = {
                                    'text': ''.join(text_parts).strip() if text_parts else "",
                                    'thought': ''.join(thought_parts).strip() if thought_parts else "",
                                    'has_thought': len(thought_parts) > 0
                                }
                                # For backward compatibility, if no thought, just return text string
                                if not result['has_thought']:
                                    return result['text']
                                return result

            # Fallback: try direct text access
            if hasattr(response, 'text') and response.text:
                return response.text.strip()

            # Enhanced Debug: Print response structure when extraction fails
            print(f"\n⚠️ WARNING: Could not extract text from Gemini response.")
            print(f"Response type: {type(response)}")
            print(f"Response attributes: {dir(response)}")

            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                print(f"\nCandidate attributes: {dir(candidate)}")
                print(f"Candidate finish_reason: {getattr(candidate, 'finish_reason', 'N/A')}")

                if hasattr(candidate, 'content'):
                    print(f"Content: {candidate.content}")
                    print(f"Content type: {type(candidate.content)}")
                    if hasattr(candidate.content, 'parts'):
                        parts = candidate.content.parts
                        if parts is not None:
                            print(f"Number of parts: {len(parts)}")
                            for i, part in enumerate(parts):
                                print(f"\n  Part {i}:")
                                print(f"    Type: {type(part)}")
                                print(f"    Attributes: {dir(part)}")
                                # Try to get any string representation
                                for attr in ['text', 'thought', 'content', 'data']:
                                    if hasattr(part, attr):
                                        val = getattr(part, attr)
                                        print(f"    {attr}: {val}")
                        else:
                            print(f"Parts is None")

            # Try to convert response to string as last resort
            response_str = str(response)
            if response_str and response_str != "":
                print(f"⚠️ Using string representation of response")
                return response_str

            # Return error message instead of empty string
            error_msg = "Error: Unable to extract response from Gemini API. Response was empty or malformed."
            print(f"❌ {error_msg}")
            return error_msg

        except ValueError as e:
            # Handle validation errors
            error_msg = f"Validation error: {e}"
            print(f"❌ {error_msg}")
            return f"Error: {str(e)}"

        except Exception as e:
            error_msg = f"Error generating content from Gemini: {e}"
            print(f"❌ {error_msg}")
            print(f"Exception type: {type(e).__name__}")
            print(f"Model: {self.model_name}")
            print(f"Prompt length: {len(prompt) if isinstance(prompt, str) else 'N/A'}")
            import traceback
            traceback.print_exc()

            if 'response' in locals():
                print(f"\nResponse object available: {type(response)}")
                try:
                    print(f"Response: {response}")
                except:
                    print("Could not print response object")

            # Check for common errors
            error_str = str(e)
            if "quota" in error_str.lower():
                return "Error: API quota exceeded. Please check your Gemini API quota."
            elif "api key" in error_str.lower() or "authentication" in error_str.lower():
                return "Error: API authentication failed. Please check your GEMINI_API_KEY."
            elif "model" in error_str.lower():
                return f"Error: Invalid model '{self.model_name}'. Try 'gemini-1.5-flash' or 'gemini-2.0-flash-exp'."
            else:
                return f"Error: Gemini API call failed - {str(e)}"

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
        model_name = kwargs.get("model_name", "gemini-2.5-flash-lite")
        api_key = kwargs.get("api_key", None)
        return GeminiProvider(model_name=model_name, api_key=api_key)
    else:
        raise ValueError(f"Unknown provider type: {provider_type}. Choose 'qwen' or 'gemini'.")
