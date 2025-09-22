# %%
from transformers import AlbertTokenizer, AlbertModel

model_name = "yandex/RuLeanALBERT"

tokenizer = AlbertTokenizer.from_pretrained(model_name)
model = AlbertModel.from_pretrained(model_name)
