import asyncio
import time
import random
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import openai
import anthropic
import google.generativeai as genai


@dataclass
class ModelResponse:
    model_name: str
    content: str
    duration: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    error: Optional[str] = None


class BaseModelProvider:
    def __init__(self, model_name: str, api_key: str = None):
        self.model_name = model_name
        self.api_key = api_key
        self.initialized = False
        
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        raise NotImplementedError("Subclasses must implement generate method")


class MockModelProvider(BaseModelProvider):
    def __init__(self, model_name: str):
        super().__init__(model_name)
        self.initialized = True
        
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        start_time = time.time()
        
        # 模拟随机延迟
        delay = random.uniform(1.0, 3.0)
        await asyncio.sleep(delay)
        
        # 生成模拟回复
        mock_responses = [
            f"这是来自{self.model_name}的模拟回复：'{prompt}'",
            f"根据你的提问 '{prompt}'，{self.model_name} 为你提供以下建议...",
            f"关于 '{prompt}'，我的分析如下：这是一个很好的问题，让我为你详细解答。"
        ]
        
        response = random.choice(mock_responses)
        duration = time.time() - start_time
        
        return ModelResponse(
            model_name=self.model_name,
            content=response,
            duration=duration,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(response.split()),
            total_tokens=len(prompt.split()) + len(response.split())
        )


class OpenAIModelProvider(BaseModelProvider):
    def __init__(self, model_name: str, api_key: str):
        super().__init__(model_name, api_key)
        try:
            openai.api_key = api_key
            self.initialized = True
        except Exception as e:
            print(f"Failed to initialize OpenAI provider: {e}")
            self.initialized = False
            
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        start_time = time.time()
        
        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                **kwargs
            )
            
            duration = time.time() - start_time
            content = response.choices[0].message.content
            
            return ModelResponse(
                model_name=self.model_name,
                content=content,
                duration=duration,
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens
            )
            
        except Exception as e:
            duration = time.time() - start_time
            return ModelResponse(
                model_name=self.model_name,
                content="",
                duration=duration,
                error=str(e)
            )


class AnthropicModelProvider(BaseModelProvider):
    def __init__(self, model_name: str, api_key: str):
        super().__init__(model_name, api_key)
        try:
            self.client = anthropic.AsyncAnthropic(api_key=api_key)
            self.initialized = True
        except Exception as e:
            print(f"Failed to initialize Anthropic provider: {e}")
            self.initialized = False
            
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        start_time = time.time()
        
        try:
            response = await self.client.messages.create(
                model=self.model_name,
                max_tokens=kwargs.get('max_tokens', 1024),
                temperature=kwargs.get('temperature', 0.7),
                messages=[{"role": "user", "content": prompt}]
            )
            
            duration = time.time() - start_time
            content = response.content[0].text
            
            return ModelResponse(
                model_name=self.model_name,
                content=content,
                duration=duration,
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
                total_tokens=response.usage.input_tokens + response.usage.output_tokens
            )
            
        except Exception as e:
            duration = time.time() - start_time
            return ModelResponse(
                model_name=self.model_name,
                content="",
                duration=duration,
                error=str(e)
            )


class GeminiModelProvider(BaseModelProvider):
    def __init__(self, model_name: str, api_key: str):
        super().__init__(model_name, api_key)
        try:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(model_name)
            self.initialized = True
        except Exception as e:
            print(f"Failed to initialize Gemini provider: {e}")
            self.initialized = False
            
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        start_time = time.time()
        
        try:
            response = await self.model.generate_content_async(
                prompt,
                generation_config={
                    "temperature": kwargs.get('temperature', 0.7),
                    "max_output_tokens": kwargs.get('max_tokens', 1024)
                }
            )
            
            duration = time.time() - start_time
            content = response.text
            
            return ModelResponse(
                model_name=self.model_name,
                content=content,
                duration=duration,
                prompt_tokens=len(prompt.split()),
                completion_tokens=len(content.split()),
                total_tokens=len(prompt.split()) + len(content.split())
            )
            
        except Exception as e:
            duration = time.time() - start_time
            return ModelResponse(
                model_name=self.model_name,
                content="",
                duration=duration,
                error=str(e)
            )


class ModelHub:
    def __init__(self):
        self.providers: Dict[str, BaseModelProvider] = {}
        
    def add_model(self, provider: BaseModelProvider):
        if provider.initialized:
            self.providers[provider.model_name] = provider
            return True
        return False
        
    def remove_model(self, model_name: str):
        if model_name in self.providers:
            del self.providers[model_name]
            return True
        return False
        
    def get_available_models(self) -> List[str]:
        return list(self.providers.keys())
        
    async def run_parallel(self, prompt: str, model_names: List[str], **kwargs) -> List[ModelResponse]:
        tasks = []
        
        for model_name in model_names:
            if model_name in self.providers:
                task = asyncio.create_task(
                    self.providers[model_name].generate(prompt, **kwargs)
                )
                tasks.append(task)
        
        # 并发执行并按完成顺序返回结果
        responses = []
        for task in asyncio.as_completed(tasks):
            response = await task
            responses.append(response)
            
        return responses