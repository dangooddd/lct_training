# %%
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_checkpoint = "cointegrated/rubert-tiny-sentiment-balanced"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(model_checkpoint)
if torch.cuda.is_available():
    model.cuda()


def get_sentiment(text, return_type="label"):
    """Calculate sentiment of a text. `return_type` can be 'label', 'score' or 'proba'"""
    with torch.no_grad():
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(
            model.device
        )
        proba = torch.sigmoid(model(**inputs).logits).cpu().numpy()[0]
    if return_type == "label":
        return model.config.id2label[proba.argmax()]
    elif return_type == "score":
        return proba.dot([-1, 0, 1])
    return proba


text = "Выгодные проценты по накопительному счету (выше, чем в Сбербанке и это хорошо)."
# classify the text
print(get_sentiment(text, "label"))  # negative
# score the text on the scale from -1 (very negative) to +1 (very positive)
print(get_sentiment(text, "score"))  # -0.5894946306943893
# calculate probabilities of all labels
print(get_sentiment(text, "proba"))  # [0.7870447  0.4947824  0.19755007]

# %%
tokenizer = AutoTokenizer.from_pretrained("MonoHime/rubert-base-cased-sentiment-new")
model = AutoModelForSequenceClassification.from_pretrained(
    "MonoHime/rubert-base-cased-sentiment-new", return_dict=True
)


def predict(text):
    inputs = tokenizer(
        text, max_length=512, padding=True, truncation=True, return_tensors="pt"
    )
    outputs = model(**inputs)
    predicted = torch.nn.functional.softmax(outputs.logits, dim=1)
    return predicted


predict(text)
