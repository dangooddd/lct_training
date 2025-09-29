from pymongo import MongoClient
from ..config import MONGO_HOST, MONGO_PORT, RAW_DB_NAME
from tqdm import tqdm
import typer

LLM_BEFORE_CLEAN = "Список"
LLM_AFTER_CLEAN = "Вывод"
LLM_REMOVE_WORD = "Список"


def between_words(first: str, second: str, text: str):
    first = first.casefold()
    second = second.casefold()
    folded_text = text.casefold()

    first_index = folded_text.find(first)
    second_index = folded_text.find(second)
    return text[first_index:second_index]


def remove_lines_with_word(word: str, text: str):
    word = word.casefold()
    lines = text.splitlines()
    filtered_text = list(filter(lambda line: word not in line.casefold(), lines))
    return "\n".join(filtered_text)


def clean_llm_sentiment(mongo_input_name: str, mongo_output_name: str):
    mongo_client = MongoClient(MONGO_HOST, MONGO_PORT)
    try:
        mongo_client.admin.command("ping")
        print("Connected to MongoDB server")
    except Exception:
        print("Server not available")
        return

    input_collection = mongo_client[RAW_DB_NAME][mongo_input_name]
    output_collection = mongo_client[RAW_DB_NAME][mongo_output_name]
    to_output = []

    for doc in tqdm(input_collection.find()):
        id = doc["id"]
        service = doc["service"]
        if output_collection.find_one({"id": id, "service": service}) is None:
            text = between_words(LLM_BEFORE_CLEAN, LLM_AFTER_CLEAN, doc["text"])
            text = remove_lines_with_word(LLM_REMOVE_WORD, text)
            to_output.append({"id": id, "service": service, "text": text})

    output_collection.insert_many(to_output)


if __name__ == "__main__":
    typer.run(clean_llm_sentiment)
