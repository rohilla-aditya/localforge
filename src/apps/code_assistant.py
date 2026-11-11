from __future__ import annotations

from src.engine.engine import InferenceEngine
from src.models.schemas import DEFAULT_MODEL

CODE_TEMPLATE = """\
You are an expert software engineer. {task_description}

```
{code}
```

Response:"""


class CodeAssistant:
    def __init__(self, engine: InferenceEngine) -> None:
        self.engine = engine

    async def explain(self, code: str, model: str = DEFAULT_MODEL) -> str:
        prompt = CODE_TEMPLATE.format(
            task_description="Explain what the following code does clearly and concisely.",
            code=code,
        )
        result = await self.engine.infer(model=model, prompt=prompt, temperature=0.2)
        return result.text.strip()

    async def review(self, code: str, model: str = DEFAULT_MODEL) -> str:
        prompt = CODE_TEMPLATE.format(
            task_description="Review the following code for bugs, security issues, and improvements.",
            code=code,
        )
        result = await self.engine.infer(model=model, prompt=prompt, temperature=0.3)
        return result.text.strip()

    async def complete(self, code: str, model: str = DEFAULT_MODEL) -> str:
        prompt = CODE_TEMPLATE.format(
            task_description="Complete the following code snippet. Only output the completed code.",
            code=code,
        )
        result = await self.engine.infer(model=model, prompt=prompt, temperature=0.1)
        return result.text.strip()
