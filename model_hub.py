import asyncio
import time
import os
from typing import Dict, List, Optional, Any, Tuple

class ModelResult:
    """Data class to hold results from model inference"""
    def __init__(self,
                 model_name: str,
                 response: str,
                 success: bool = True,
                 error: Optional[str] = None,
                 tokens_used: Optional[int] = None,
                 time_taken: Optional[float] = None):
        self.model_name = model_name
        self.response = response
        self.success = success
        self.error = error
        self.tokens_used = tokens_used
        self.time_taken = time_taken

class ModelHub:
    """Centralized hub for managing multiple LLM models and running parallel inference"""
    def __init__(self, api_keys: Optional[Dict[str, str]] = None):
        self.models: Dict[str, Any] = {}
        self.api_keys = api_keys or {}
        self._load_models()

    def _load_models(self):
        """Load supported models (this will be extended as we add more providers)"""
        
        # Handle OpenAI separately with comprehensive error checking
        try:
            # Check if API key is available and not empty
            openai_api_key = self.api_keys.get("openai") or os.environ.get("OPENAI_API_KEY")
            if openai_api_key and openai_api_key.strip() != "":
                # Import OpenAI modules
                from openai import OpenAI
                from openai import OpenAIError
                # Try to create the client
                try:
                    self.models["openai"] = OpenAI(api_key=openai_api_key.strip())
                except OpenAIError as e:
                    # Handle API key errors
                    pass
                except Exception as e:
                    # Handle any other errors
                    pass
        except Exception:
            # Catch any other errors when trying to load OpenAI
            pass
        
        # Handle Anthropic
        try:
            from anthropic import Anthropic
            from anthropic import AnthropicError
            anthropic_api_key = self.api_keys.get("anthropic") or os.environ.get("ANTHROPIC_API_KEY")
            if anthropic_api_key:
                try:
                    self.models["anthropic"] = Anthropic(api_key=anthropic_api_key)
                except AnthropicError:
                    pass
                except Exception:
                    pass
        except ImportError:
            pass
        except Exception:
            pass
        
        # Handle Gemini
        try:
            import google.generativeai as genai
            gemini_api_key = self.api_keys.get("gemini") or os.environ.get("GOOGLE_API_KEY")
            if gemini_api_key:
                try:
                    self.models["gemini"] = genai
                    self.models["gemini"].configure(api_key=gemini_api_key)
                except Exception:
                    pass
        except ImportError:
            pass
        except Exception:
            pass

    async def _call_openai(self, prompt: str, model: str = "gpt-3.5-turbo", **kwargs) -> ModelResult:
        """Call OpenAI model asynchronously"""
        start_time = time.time()
        try:
            if "openai" not in self.models:
                return ModelResult(
                    model_name=f"OpenAI {model}",
                    response="",
                    success=False,
                    error="OpenAI model not available - API key may be missing or invalid",
                    time_taken=time.time() - start_time
                )
                
            response = await self.models["openai"].chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                **kwargs
            )
            time_taken = time.time() - start_time
            return ModelResult(
                model_name=f"OpenAI {model}",
                response=response.choices[0].message.content,
                success=True,
                tokens_used=response.usage.total_tokens,
                time_taken=time_taken
            )
        except Exception as e:
            time_taken = time.time() - start_time
            return ModelResult(
                model_name=f"OpenAI {model}",
                response="",
                success=False,
                error=str(e),
                time_taken=time_taken
            )

    async def _call_anthropic(self, prompt: str, model: str = "claude-3-sonnet-20240229", **kwargs) -> ModelResult:
        """Call Anthropic model asynchronously"""
        start_time = time.time()
        try:
            response = await self.models["anthropic"].messages.create(
                model=model,
                max_tokens=kwargs.get("max_tokens", 1024),
                messages=[{"role": "user", "content": prompt}],
                **{k: v for k, v in kwargs.items() if k != "max_tokens"}
            )
            time_taken = time.time() - start_time
            return ModelResult(
                model_name=f"Anthropic {model}",
                response=response.content[0].text,
                success=True,
                tokens_used=response.usage.input_tokens + response.usage.output_tokens,
                time_taken=time_taken
            )
        except Exception as e:
            time_taken = time.time() - start_time
            return ModelResult(
                model_name=f"Anthropic {model}",
                response="",
                success=False,
                error=str(e),
                time_taken=time_taken
            )

    async def _call_gemini(self, prompt: str, model: str = "gemini-pro", **kwargs) -> ModelResult:
        """Call Gemini model asynchronously"""
        start_time = time.time()
        try:
            model_instance = self.models["gemini"].GenerativeModel(model)
            response = await model_instance.generate_content_async(prompt, **kwargs)
            time_taken = time.time() - start_time
            return ModelResult(
                model_name=f"Gemini {model}",
                response=response.text,
                success=True,
                tokens_used=response.usage_metadata.total_token_count if hasattr(response, 'usage_metadata') else None,
                time_taken=time_taken
            )
        except Exception as e:
            time_taken = time.time() - start_time
            return ModelResult(
                model_name=f"Gemini {model}",
                response="",
                success=False,
                error=str(e),
                time_taken=time_taken
            )

    async def run_parallel_inference(self, prompt: str, model_configs: List[Dict[str, Any]]) -> List[ModelResult]:
        """Run parallel inference across multiple models"""
        tasks = []
        
        for config in model_configs:
            provider = config.get("provider", "").lower()
            model = config.get("model", "")
            params = config.get("params", {})
            
            if provider == "openai" and "openai" in self.models:
                task = self._call_openai(prompt, model, **params)
                tasks.append(task)
            elif provider == "anthropic" and "anthropic" in self.models:
                task = self._call_anthropic(prompt, model, **params)
                tasks.append(task)
            elif provider == "gemini" and "gemini" in self.models:
                task = self._call_gemini(prompt, model, **params)
                tasks.append(task)

        if not tasks:
            return [ModelResult(model_name="Error", response="No supported models configured or available", success=False)]

        return await asyncio.gather(*tasks)

    def get_supported_providers(self) -> List[str]:
        """Get list of supported providers"""
        return list(self.models.keys())