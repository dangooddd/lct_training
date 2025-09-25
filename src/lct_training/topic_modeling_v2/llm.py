import asyncio
from ollama import AsyncClient
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filename="logs/llm.log",
)
logger = logging.getLogger(__name__)


async def process_single_text(
    semaphore: asyncio.Semaphore,
    client: AsyncClient,
    id: str,
    service: str,
    text: str,
    system_prompt: str,
    model: str = "gemma3:12b",
) -> dict:
    """Обрабатывает один текст через Ollama"""

    async with semaphore:
        try:
            response = await client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                ],
            )

            return {
                "id": id,
                "text": response["message"]["content"],
                "service": service,
            }

        except Exception as e:
            logger.error(f"Ошибка обработки текста {service}:{id}: {str(e)}")

            return {
                "id": id,
                "service": service,
                "text": "",
            }


async def process_batch(
    client: AsyncClient,
    semaphore: asyncio.Semaphore,
    batch: list[dict],
    system_prompt: str,
    model: str = "gemma3:12b",
) -> list[dict]:
    """Обрабатывает пакет текстов асинхронно"""
    tasks = [
        process_single_text(
            semaphore=semaphore,
            client=client,
            id=item["id"],
            service=item["service"],
            text=item["text"],
            system_prompt=system_prompt,
            model=model,
        )
        for item in batch
    ]
    return await asyncio.gather(*tasks)


async def process_texts():
    pass
