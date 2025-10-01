from pymongo import MongoClient
from markdown_it import MarkdownIt
from mdit_plain.renderer import RendererPlain
from ..config import MONGO_HOST, MONGO_PORT, RAW_DB_NAME
from tqdm import tqdm
from typer import Typer

app = Typer()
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


def remove_md(text: str):
    parser = MarkdownIt(renderer_cls=RendererPlain)
    return parser.render(text)


def split_and_remove_empty(text: str):
    lines = text.splitlines()
    lines = [line.strip() for line in lines]
    return list(filter(lambda line: len(line) != 0 and line != "**-", lines))


@app.command()
def clean_llm(mongo_input_name: str, mongo_output_name: str):
    mongo_client = MongoClient(MONGO_HOST, MONGO_PORT)
    try:
        mongo_client.admin.command("ping")
        print("Connected to MongoDB server")
    except Exception:
        print("Server not available")
        return

    db = mongo_client[RAW_DB_NAME]
    input_collection = db[mongo_input_name]
    output_collection = db[mongo_output_name]
    to_output = []

    for doc in tqdm(input_collection.find()):
        id = doc["id"]
        service = doc["service"]
        if output_collection.find_one({"id": id, "service": service}) is None:
            text = between_words(LLM_BEFORE_CLEAN, LLM_AFTER_CLEAN, doc["text"])
            text = remove_lines_with_word(LLM_REMOVE_WORD, text)
            to_output.append({"id": id, "service": service, "text": text})

    output_collection.insert_many(to_output)


@app.command()
def split(mongo_input_name: str, mongo_output_name: str, force_append: bool = False):
    mongo_client = MongoClient(MONGO_HOST, MONGO_PORT)
    try:
        mongo_client.admin.command("ping")
        print("Connected to MongoDB server")
    except Exception:
        print("Server not available")
        return

    db = mongo_client[RAW_DB_NAME]
    input_collection = db[mongo_input_name]
    output_collection = db[mongo_output_name]
    to_output = []

    for doc in tqdm(input_collection.find()):
        id = doc["id"]
        service = doc["service"]
        text = doc["text"]

        if force_append or output_collection.find_one() is None:
            text = remove_md(text)
            lines = split_and_remove_empty(text)
            to_output.extend(
                [{"text": line, "id": id, "service": service} for line in lines]
            )

    output_collection.insert_many(to_output)


if __name__ == "__main__":
    app()
