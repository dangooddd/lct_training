import asyncio
import logging
import typer
from ollama import AsyncClient
from ..config import (
    BEFORE_AUGMENTATION_COLLECTION,
    MONGO_HOST,
    MONGO_PORT,
    RAW_DB_NAME,
)
from tqdm import tqdm
from pymongo.synchronous.mongo_client import MongoClient
from . import SYSTEM_PROMPT, create_messages

OLLAMA_AUGMENTED_COLLECTION = "ollama_augmented"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filename="logs/llm.log",
    filemode="w",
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
                messages=create_messages(text=text, system_prompt=system_prompt),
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


async def process_texts(
    model: str,
    batch_size: int,
    num_workers: int,
    mongo_input_name: str,
    mongo_output_name: str,
    append: bool = False,
):
    mongo_client = MongoClient(MONGO_HOST, MONGO_PORT)
    try:
        mongo_client.admin.command("ping")
        print("Connected to MongoDB server")
    except Exception:
        print("Server not available")
        return

    ollama_client = AsyncClient()
    semaphore = asyncio.Semaphore(num_workers)
    out_collection = mongo_client[RAW_DB_NAME][mongo_output_name]
    batch = []
    llm_dataset = []

    for i, doc in tqdm(enumerate(mongo_client[RAW_DB_NAME][mongo_input_name].find())):
        if not append and (
            out_collection.find_one({"id": doc["id"], "service": doc["service"]})
            is not None
        ):
            continue

        batch.append(doc)

        if len(batch) == batch_size:
            processed_batch = await process_batch(
                model=model,
                client=ollama_client,
                semaphore=semaphore,
                batch=batch,
                system_prompt=SYSTEM_PROMPT,
            )
            logger.info(f"Processing batch {(i + 1) // batch_size}")
            out_collection.insert_many(processed_batch)
            llm_dataset.extend(processed_batch)
            batch.clear()

    return llm_dataset


def augment_collection(
    batch_size: int = 8,
    num_workers: int = 128,
    model: str = "gemma3:12b",
    mongo_input_name: str = BEFORE_AUGMENTATION_COLLECTION,
    mongo_output_name: str = OLLAMA_AUGMENTED_COLLECTION,
    append: bool = False,
):
    asyncio.run(
        process_texts(
            model=model,
            num_workers=num_workers,
            batch_size=batch_size,
            mongo_input_name=mongo_input_name,
            mongo_output_name=mongo_output_name,
            append=append,
        )
    )


if __name__ == "__main__":
    typer.run(augment_collection)
