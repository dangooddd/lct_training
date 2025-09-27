from vllm import LLM, SamplingParams
import logging
from typer import Typer
from tqdm import tqdm
from pymongo.synchronous.mongo_client import MongoClient
from ..config import (
    MONGO_HOST,
    MONGO_PORT,
    RAW_DB_NAME,
)

SYSTEM_PROMPT = """
Ты анализируешь отзывы о газпромбанке.
Собирай ключевые идеи отзыва и выписывывай услуги и ключевые слова.
Выходной формат:
- Краткое описание отзыва
- Список с основными идеями отзыва
- Список с услугами, фигурирующими в отзыве
- Вывод об отзыве
"""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filename="logs/llm.log",
    filemode="a",
)
logger = logging.getLogger(__name__)


def create_messages(text: str, system_prompt: str):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]


def process_batch(llm: LLM, batch: list[dict], system_prompt: str):
    sampling_params = SamplingParams(n=2, max_tokens=4096)
    results = llm.chat(
        messages=[
            create_messages(document["text"], system_prompt) for document in batch
        ],
        sampling_params=sampling_params,
    )

    return [
        {
            "text": result.outputs[0].text,
            "id": document["id"],
            "service": document["service"],
        }
        for result, document in zip(results, batch)
    ]


def process_texts(
    model: str,
    batch_size: int,
    mongo_input_name: str,
    mongo_output_name: str,
):
    mongo_client = MongoClient(MONGO_HOST, MONGO_PORT)
    out_collection = mongo_client[RAW_DB_NAME][mongo_output_name]

    llm = LLM(
        model,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.92,
        max_num_seqs=4,
    )
    batch = []
    llm_dataset = []

    for i, document in tqdm(
        enumerate(mongo_client[RAW_DB_NAME][mongo_input_name].find())
    ):
        if out_collection.find_one({"id": document["id"]}) is not None:
            continue

        batch.append(document)

        if len(batch) == batch_size:
            processed_batch = process_batch(
                llm=llm, batch=batch, system_prompt=SYSTEM_PROMPT
            )
            logger.info(f"Processed batch {(i + 1) // batch_size}")
            out_collection.insert_many(processed_batch)
            llm_dataset.extend(processed_batch)
            batch.clear()

    return llm_dataset


if __name__ == "__main__":
    app = Typer()

    @app.command()
    def process(
        batch_size: int = 1,
        model: str = "RedHatAI/gemma-3-12b-it-quantized.w4a16",
        mongo_input_name="before_llm",
        mongo_output_name="after_llm",
    ):
        process_texts(
            model=model,
            batch_size=batch_size,
            mongo_input_name=mongo_input_name,
            mongo_output_name=mongo_output_name,
        )

    app()
