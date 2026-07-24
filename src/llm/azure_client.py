"""Azure OpenAI chat client (dùng cho contextual retrieval + HyDE).

openai>=1.x, class AzureOpenAI. Auth = API key qua biến môi trường.
Lưu ý: `model` truyền vào là TÊN DEPLOYMENT trên Azure, không phải model id.
Prompt caching bật tự động (>=1024 token, prefix giống nhau) -> đặt nội dung
tĩnh (bài viết) ở đầu messages để tái dùng cache giữa các chunk cùng bài.

Docs: https://learn.microsoft.com/azure/ai-foundry/openai/chatgpt-quickstart
"""
import os
import time


class AzureChat:
    def __init__(self, cfg: dict):
        acfg = cfg["azure"]
        self.deployment = acfg["chat_deployment"]
        self.api_version = acfg.get("api_version", "2024-10-21")
        self.endpoint_env = acfg.get("endpoint_env", "AZURE_OPENAI_ENDPOINT")
        self.api_key_env = acfg.get("api_key_env", "AZURE_OPENAI_API_KEY")
        self.max_retries = acfg.get("max_retries", 4)
        self._client = None

    def _load(self):
        if self._client is not None:
            return
        from openai import AzureOpenAI

        endpoint = os.environ.get(self.endpoint_env)
        api_key = os.environ.get(self.api_key_env)
        if not endpoint or not api_key:
            raise RuntimeError(
                f"Thiếu biến môi trường {self.endpoint_env} / {self.api_key_env}."
            )
        self._client = AzureOpenAI(
            azure_endpoint=endpoint, api_key=api_key, api_version=self.api_version,
        )

    def chat(self, messages: list[dict], max_tokens: int = 256,
             temperature: float = 0.0) -> str:
        """Gọi chat completion, retry backoff cho rate-limit/lỗi mạng."""
        self._load()
        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.deployment, messages=messages,
                    max_tokens=max_tokens, temperature=temperature,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as err:
                last_err = err
                time.sleep(2 ** attempt)
        raise last_err
