import asyncio
import time
import random
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

@dataclass
class ModelResponse:
    model_name: str
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    duration: float = 0.0
    success: bool = True
    error: Optional[str] = None

@dataclass
class ModelConfig:
    model_name: str
    api_key: str = ""
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 1.0

class BaseModel:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.mock_mode = False
    
    async def generate(self, prompt: str, chat_history: List[Dict[str, str]]) -> ModelResponse:
        raise NotImplementedError("Subclasses must implement generate method")

class OpenAIModel(BaseModel):
    async def generate(self, prompt: str, chat_history: List[Dict[str, str]]) -> ModelResponse:
        start_time = time.time()
        
        if self.mock_mode:
            await asyncio.sleep(random.uniform(1.0, 3.0))
            prompt_tokens = len(prompt.split()) * 2
            completion_tokens = random.randint(100, 500)
            return ModelResponse(
                model_name="OpenAI (GPT-4o)",
                content=f"这是OpenAI模型对提问 '{prompt}' 的虚拟回复。\n\n这是模拟的AI响应内容，展示了多模型并行调用功能。",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                duration=time.time() - start_time
            )
        
        try:
            import openai
            openai.api_key = self.config.api_key
            
            messages = chat_history + [{"role": "user", "content": prompt}]
            response = await openai.ChatCompletion.acreate(
                model="gpt-3.5-turbo",
                messages=messages,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p
            )
            
            duration = time.time() - start_time
            return ModelResponse(
                model_name="OpenAI (GPT-4o)",
                content=response.choices[0].message.content,
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
                duration=duration
            )
        except Exception as e:
            return ModelResponse(
                model_name="OpenAI (GPT-4o)",
                content="",
                duration=time.time() - start_time,
                success=False,
                error=str(e)
            )

class AnthropicModel(BaseModel):
    async def generate(self, prompt: str, chat_history: List[Dict[str, str]]) -> ModelResponse:
        start_time = time.time()
        
        if self.mock_mode:
            await asyncio.sleep(random.uniform(1.5, 3.5))
            prompt_tokens = len(prompt.split()) * 2
            completion_tokens = random.randint(150, 600)
            return ModelResponse(
                model_name="Anthropic (Claude 3 Opus)",
                content=f"这是Anthropic Claude模型对提问 '{prompt}' 的虚拟回复。\n\nClaude是一个强大的AI助手，可以处理复杂的任务和长文本。",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                duration=time.time() - start_time
            )
        
        try:
            import anthropic
            client = anthropic.AsyncAnthropic(api_key=self.config.api_key)
            
            messages = [{"role": m["role"], "content": m["content"]} for m in chat_history] + [{"role": "user", "content": prompt}]
            response = await client.messages.create(
                model="claude-3-opus-20240229",
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                messages=messages
            )
            
            duration = time.time() - start_time
            return ModelResponse(
                model_name="Anthropic (Claude 3 Opus)",
                content=response.content[0].text,
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
                total_tokens=response.usage.input_tokens + response.usage.output_tokens,
                duration=duration
            )
        except Exception as e:
            return ModelResponse(
                model_name="Anthropic (Claude 3 Opus)",
                content="",
                duration=time.time() - start_time,
                success=False,
                error=str(e)
            )

class GeminiModel(BaseModel):
    async def generate(self, prompt: str, chat_history: List[Dict[str, str]]) -> ModelResponse:
        start_time = time.time()
        
        if self.mock_mode:
            await asyncio.sleep(random.uniform(0.8, 2.5))
            prompt_tokens = len(prompt.split()) * 2
            completion_tokens = random.randint(120, 450)
            return ModelResponse(
                model_name="Google (Gemini 1.5 Pro)",
                content=f"这是Google Gemini模型对提问 '{prompt}' 的虚拟回复。\n\nGemini具有强大的多模态理解能力和超快的响应速度。",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                duration=time.time() - start_time
            )
        
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.config.api_key)
            
            model = genai.GenerativeModel("gemini-1.5-pro")
            
            chat_session = model.start_chat(
                history=[{"role": "user" if m["role"] == "user" else "model", "parts": [m["content"]]} for m in chat_history]
            )
            
            response = await chat_session.send_message_async(
                prompt,
                generation_config={
                    "max_output_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature,
                    "top_p": self.config.top_p
                }
            )
            
            duration = time.time() - start_time
            return ModelResponse(
                model_name="Google (Gemini 1.5 Pro)",
                content=response.text,
                prompt_tokens=response.usage_metadata.prompt_token_count,
                completion_tokens=response.usage_metadata.candidates_token_count,
                total_tokens=response.usage_metadata.total_token_count,
                duration=duration
            )
        except Exception as e:
            return ModelResponse(
                model_name="Google (Gemini 1.5 Pro)",
                content="",
                duration=time.time() - start_time,
                success=False,
                error=str(e)
            )

class ModelHub:
    def __init__(self):
        self.models: Dict[str, BaseModel] = {}
        self.mock_mode = False
    
    def add_model(self, model: BaseModel):
        model.mock_mode = self.mock_mode
        self.models[model.config.model_name] = model
    
    def set_mock_mode(self, enabled: bool):
        self.mock_mode = enabled
        for model in self.models.values():
            model.mock_mode = enabled
    
    async def run_parallel(self, prompt: str, chat_history: List[Dict[str, str]]) -> List[ModelResponse]:
        tasks = []
        for model in self.models.values():
            task = asyncio.create_task(model.generate(prompt, chat_history))
            tasks.append(task)
        
        results = []
        for task in asyncio.as_completed(tasks):
            result = await task
            results.append(result)
        
        return results
