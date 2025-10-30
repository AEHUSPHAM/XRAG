#!/usr/bin/env python3
"""
Diagnostic script to test Gemini API connectivity and response extraction.
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_gemini_api():
    """Test Gemini API with different configurations."""

    print("=" * 70)
    print("GEMINI API DIAGNOSTIC TEST")
    print("=" * 70)

    # Check API key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("❌ ERROR: GEMINI_API_KEY not found in environment")
        print("   Please set it in your .env file")
        return False

    print(f"✓ API Key found: {api_key[:10]}...{api_key[-4:]}")

    # Try to import google.genai
    try:
        from google import genai
        print("✓ google-genai package installed")
    except ImportError:
        print("❌ ERROR: google-genai package not installed")
        print("   Run: pip install google-genai")
        return False

    # Initialize client
    try:
        client = genai.Client(api_key=api_key)
        print("✓ Gemini client initialized")
    except Exception as e:
        print(f"❌ ERROR: Failed to initialize Gemini client: {e}")
        return False

    # Test different model names
    models_to_test = [
        "gemini-2.5-flash",
        "gemini-2.0-flash-exp",
        "gemini-1.5-flash",
        "gemini-1.5-pro"
    ]

    test_prompt = "Say 'Hello' and nothing else."

    for model_name in models_to_test:
        print(f"\n{'─' * 70}")
        print(f"Testing model: {model_name}")
        print(f"{'─' * 70}")

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=test_prompt,
                config={
                    "temperature": 0.3,
                    "max_output_tokens": 100
                }
            )

            print(f"✓ API call successful")
            print(f"  Response type: {type(response)}")

            # Check response attributes
            print(f"  Has 'text' attribute: {hasattr(response, 'text')}")
            print(f"  Has 'candidates' attribute: {hasattr(response, 'candidates')}")

            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                print(f"  Candidate type: {type(candidate)}")
                print(f"  Finish reason: {getattr(candidate, 'finish_reason', 'N/A')}")

                if hasattr(candidate, 'content'):
                    content = candidate.content
                    print(f"  Content type: {type(content)}")
                    print(f"  Has 'parts': {hasattr(content, 'parts')}")

                    if hasattr(content, 'parts'):
                        parts = content.parts
                        print(f"  Parts type: {type(parts)}")
                        print(f"  Parts is None: {parts is None}")

                        if parts is not None:
                            print(f"  Number of parts: {len(parts)}")

                            for i, part in enumerate(parts):
                                print(f"\n  Part {i}:")
                                print(f"    Type: {type(part)}")
                                print(f"    Has 'text': {hasattr(part, 'text')}")
                                print(f"    Has 'thought': {hasattr(part, 'thought')}")

                                if hasattr(part, 'text') and part.text:
                                    print(f"    Text: '{part.text}'")
                                if hasattr(part, 'thought') and part.thought:
                                    print(f"    Thought: '{part.thought}'")

            # Try direct text access
            if hasattr(response, 'text'):
                print(f"\n✓ Direct text access: '{response.text}'")

            print(f"\n✅ Model '{model_name}' works!")
            return True

        except Exception as e:
            print(f"❌ Model '{model_name}' failed: {e}")
            print(f"   Exception type: {type(e).__name__}")
            import traceback
            traceback.print_exc()

    return False

def test_llm_provider():
    """Test the llm_provider module."""
    print("\n" + "=" * 70)
    print("TESTING llm_provider.py")
    print("=" * 70)

    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from llm_provider import GeminiProvider

        api_key = os.getenv("GEMINI_API_KEY")

        # Test with gemini-2.5-flash
        print("\nInitializing GeminiProvider with gemini-2.5-flash...")
        provider = GeminiProvider(model_name="gemini-2.5-flash", api_key=api_key)

        print("Sending test prompt...")
        response = provider.generate("Say 'Hello' and nothing else.", max_tokens=100)

        print(f"\nResponse type: {type(response)}")

        if isinstance(response, dict):
            print("✓ Response is dict (has thought)")
            print(f"  Text: '{response.get('text', '')}'")
            print(f"  Thought: '{response.get('thought', '')}'")
            print(f"  Has thought: {response.get('has_thought', False)}")
        elif isinstance(response, str):
            print("✓ Response is string")
            print(f"  Text: '{response}'")
        else:
            print(f"⚠️ Unexpected response type: {type(response)}")
            print(f"  Response: {response}")

        if response:
            print("\n✅ llm_provider works!")
            return True
        else:
            print("\n❌ llm_provider returned empty response")
            return False

    except Exception as e:
        print(f"\n❌ llm_provider test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("\n")

    # Test direct API
    api_works = test_gemini_api()

    # Test llm_provider
    provider_works = test_llm_provider()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Direct API: {'✅ PASS' if api_works else '❌ FAIL'}")
    print(f"llm_provider: {'✅ PASS' if provider_works else '❌ FAIL'}")
    print("=" * 70)

    sys.exit(0 if (api_works and provider_works) else 1)
