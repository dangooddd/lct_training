from markdown_it import MarkdownIt
from mdit_plain.renderer import RendererPlain
from ..config import RAW_DB_NAME
from .. import mongo_client
from tqdm import tqdm
from typer import Typer

app = Typer()
LLM_CLEAN = [("Список", "Вывод"), ("идеи", "Вывод")]
LLM_REMOVE_WORD = ["Список", "идеи"]


def between_words(first: str, second: str, text: str):
    first = first.casefold()
    second = second.casefold()
    folded_text = text.casefold()

    first_index = folded_text.find(first)
    first_index = 0 if first_index == -1 else first_index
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
    db = mongo_client[RAW_DB_NAME]
    input_collection = db[mongo_input_name]
    output_collection = db[mongo_output_name]
    to_output = []

    for doc in tqdm(input_collection.find()):
        id = doc["id"]
        service = doc["service"]
        text = doc["text"]

        if output_collection.find_one({"id": id, "service": service}) is None:
            for first, second in LLM_CLEAN:
                text = between_words(first, second, text)
            for clean in LLM_REMOVE_WORD:
                text = remove_lines_with_word(clean, text)
            to_output.append({"id": id, "service": service, "text": text})

    output_collection.insert_many(to_output)


@app.command()
def split(mongo_input_name: str, mongo_output_name: str, force_append: bool = False):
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
