"""
Sentiment Labeling Tool with Model Assistance

This script provides an interactive interface for manually labeling text sentiment
from MongoDB collections with AI model assistance and fine-tuning capabilities.

Features:
- True random sampling using MongoDB's $sample operator (excludes already labeled texts)
- Model-assisted labeling with real-time sentiment predictions
- Infinite labeling loop with configurable batch sizes
- Interactive fine-tuning of the sentiment model on labeled data
- Progress tracking and statistics
- Prevents duplicate labeling of the same text
- Automatic saving to raw.sentiment_dataset collection
- Color-coded interface for better readability and user experience

Usage:
    python creating_sentiment_data.py          # Start interactive labeling session
    python creating_sentiment_data.py --test   # Test MongoDB connection and model

Sentiment Labels:
    1: Positive (+)
    2: Negative (-)
    3: Neutral (=)
    4: Skip text
    5: Fine-tune model on current data
    0: Exit session

Model Features:
- Uses cointegrated/rubert-tiny-sentiment-balanced for Russian sentiment analysis
- Shows prediction confidence and sentiment score
- Can be fine-tuned on your labeled data for improved accuracy
- GPU acceleration if available
- Color-coded predictions: green (positive), red (negative), blue (neutral)

The labeled data is saved with the following structure:
{
    "_id": original MongoDB ID,
    "id": original text ID,
    "service": source service,
    "text": the actual text content,
    "sentiment": "positive"/"negative"/"neutral",
    "labeled_by": "manual",
    "created_at": timestamp
}
"""

import pymongo
import random
import sys
import os
from datetime import datetime
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from torch.utils.data import Dataset
import numpy as np
from colorama import Fore, Style, Back, init

# Initialize colorama for cross-platform colored output
init()


class SentimentLabeler:
    def __init__(self, host="localhost", port=62301, db_name="raw"):
        """Initialize MongoDB connection, collections, and sentiment model"""
        try:
            self.client = pymongo.MongoClient(host, port)
            self.db = self.client[db_name]
            self.source_collection = self.db["augmented_split"]
            self.target_collection = self.db["sentiment_dataset"]
            print(
                f"{Fore.GREEN}✓ Connected to MongoDB at {host}:{port}{Style.RESET_ALL}"
            )

            # Initialize sentiment model
            self.model_checkpoint = "cointegrated/rubert-tiny-sentiment-balanced"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_checkpoint)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_checkpoint
            )
            if torch.cuda.is_available():
                self.model.cuda()
            print(
                f"{Fore.GREEN}✓ Loaded sentiment model: {self.model_checkpoint}{Style.RESET_ALL}"
            )

        except Exception as e:
            print(f"Error initializing: {e}")
            sys.exit(1)

    def get_random_texts(self, sample_size=100):
        """Sample random texts from the augmented_split collection that are not yet labeled"""
        try:
            # Get IDs of already labeled texts to exclude them
            labeled_ids = list(self.target_collection.find({}, {"_id": 1}))
            labeled_ids = [doc["_id"] for doc in labeled_ids]

            # Build pipeline to exclude already labeled texts
            pipeline = [
                {"$match": {"_id": {"$nin": labeled_ids}}},
                {"$sample": {"size": sample_size}},
                {"$project": {"_id": 1, "id": 1, "service": 1, "text": 1}},
            ]

            texts = list(self.source_collection.aggregate(pipeline))
            print(
                f"{Fore.CYAN}Retrieved {len(texts)} random texts (excluding {len(labeled_ids)} already labeled){Style.RESET_ALL}"
            )
            return texts
        except Exception as e:
            print(f"Error sampling texts: {e}")
            return []

    def get_model_prediction(self, text):
        """Get sentiment prediction from the model"""
        try:
            with torch.no_grad():
                inputs = self.tokenizer(
                    text, return_tensors="pt", truncation=True, padding=True
                ).to(self.model.device)
                proba = torch.sigmoid(self.model(**inputs).logits).cpu().numpy()[0]

            # Get predicted label and confidence
            predicted_label = self.model.config.id2label[proba.argmax()]
            confidence = proba.max()
            score = proba.dot([-1, 0, 1])

            return {
                "label": predicted_label,
                "confidence": confidence,
                "score": score,
                "proba": proba,
            }
        except Exception as e:
            print(f"Error getting model prediction: {e}")
            return {
                "label": "unknown",
                "confidence": 0.0,
                "score": 0.0,
                "proba": [0.33, 0.33, 0.33],
            }

    def display_text_and_prompt(self, text_data):
        """Display text and prompt for sentiment labeling with model prediction"""
        text = text_data.get("text", "")

        # Get model prediction
        prediction = self.get_model_prediction(text)

        print(f"\n{Fore.YELLOW}{'=' * 80}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Text ID: {text_data.get('id', 'N/A')}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Service: {text_data.get('service', 'N/A')}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}{'-' * 80}{Style.RESET_ALL}")
        print(f"{Fore.WHITE}TEXT: {text}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}{'-' * 80}{Style.RESET_ALL}")

        # Show model prediction with color coding
        label_color = {
            "positive": Fore.GREEN,
            "negative": Fore.RED,
            "neutral": Fore.BLUE,
        }.get(prediction["label"].lower(), Fore.WHITE)

        print(
            f"\n{Fore.MAGENTA}🤖 MODEL PREDICTION: {label_color}{prediction['label'].upper()}{Style.RESET_ALL}"
        )
        print(
            f"{Fore.MAGENTA}   Confidence: {Fore.WHITE}{prediction['confidence']:.3f}{Style.RESET_ALL}"
        )
        print(
            f"{Fore.MAGENTA}   Score: {Fore.WHITE}{prediction['score']:.3f}{Style.RESET_ALL}"
        )
        print(f"{Fore.YELLOW}{'-' * 80}{Style.RESET_ALL}")

        print(f"\n{Fore.CYAN}SENTIMENT LABELING:{Style.RESET_ALL}")
        print(f"{Fore.GREEN}1: Positive (+){Style.RESET_ALL}")
        print(f"{Fore.RED}2: Negative (-){Style.RESET_ALL}")
        print(f"{Fore.BLUE}3: Neutral (=){Style.RESET_ALL}")
        print(f"{Fore.YELLOW}4: Skip this text{Style.RESET_ALL}")
        print(f"{Fore.MAGENTA}5: Fine-tune model on current data{Style.RESET_ALL}")
        print(f"{Fore.RED}0: Exit labeling session{Style.RESET_ALL}")

        while True:
            try:
                choice = input("\nEnter your choice (1-5, 0 to exit): ").strip()
                if choice == "0":
                    return "exit"
                elif choice == "1":
                    return "positive"
                elif choice == "2":
                    return "negative"
                elif choice == "3":
                    return "neutral"
                elif choice == "4":
                    return "skip"
                elif choice == "5":
                    return "finetune"
                else:
                    print(
                        f"{Fore.RED}Invalid choice. Please enter 1-5, or 0.{Style.RESET_ALL}"
                    )
            except KeyboardInterrupt:
                print(f"\n\n{Fore.RED}Labeling interrupted by user.{Style.RESET_ALL}")
                return "exit"

    def save_sentiment_label(self, original_data, sentiment, labeled_by="manual"):
        """Save sentiment label to target collection"""
        try:
            document = {
                "_id": original_data.get("_id"),
                "id": original_data.get("id"),
                "service": original_data.get("service"),
                "text": original_data.get("text"),
                "sentiment": sentiment,
                "labeled_by": labeled_by,
                "created_at": datetime.now(),
            }

            # Use upsert to avoid duplicates
            result = self.target_collection.replace_one(
                {"_id": document["_id"]}, document, upsert=True
            )

            sentiment_color = {
                "positive": Fore.GREEN,
                "negative": Fore.RED,
                "neutral": Fore.BLUE,
            }.get(sentiment, Fore.WHITE)

            if result.upserted_id:
                print(
                    f"{Fore.GREEN}✓ Saved sentiment: {sentiment_color}{sentiment}{Style.RESET_ALL}"
                )
            else:
                print(
                    f"{Fore.GREEN}✓ Updated sentiment: {sentiment_color}{sentiment}{Style.RESET_ALL}"
                )

            return True
        except Exception as e:
            print(f"Error saving sentiment: {e}")
            return False

    def get_labeling_stats(self):
        """Get statistics about current labeling progress"""
        try:
            total_labeled = self.target_collection.count_documents({})
            sentiment_counts = self.target_collection.aggregate(
                [{"$group": {"_id": "$sentiment", "count": {"$sum": 1}}}]
            )

            print(f"\n{Fore.CYAN}{'=' * 50}{Style.RESET_ALL}")
            print(f"{Fore.CYAN}LABELING STATISTICS{Style.RESET_ALL}")
            print(f"{Fore.CYAN}{'=' * 50}{Style.RESET_ALL}")
            print(
                f"{Fore.WHITE}Total labeled texts: {Fore.YELLOW}{total_labeled}{Style.RESET_ALL}"
            )
            print(f"{Fore.WHITE}Sentiment distribution:{Style.RESET_ALL}")
            for stat in sentiment_counts:
                color = {
                    "positive": Fore.GREEN,
                    "negative": Fore.RED,
                    "neutral": Fore.BLUE,
                }.get(stat["_id"], Fore.WHITE)
                print(
                    f"  {color}{stat['_id']}: {Fore.YELLOW}{stat['count']}{Style.RESET_ALL}"
                )
            print(f"{Fore.CYAN}{'=' * 50}{Style.RESET_ALL}")
        except Exception as e:
            print(f"Error getting statistics: {e}")

    def finetune_model(self):
        """Fine-tune the model on the labeled data"""
        try:
            # Get labeled data
            labeled_data = list(self.target_collection.find({}))
            if len(labeled_data) < 10:
                print(
                    f"{Fore.YELLOW}Not enough labeled data for fine-tuning. Need at least 10 samples, have {len(labeled_data)}{Style.RESET_ALL}"
                )
                return False

            print(
                f"{Fore.MAGENTA}Fine-tuning model on {len(labeled_data)} labeled samples...{Style.RESET_ALL}"
            )

            # Prepare data for training
            texts = [doc["text"] for doc in labeled_data]
            labels = [self.sentiment_to_label(doc["sentiment"]) for doc in labeled_data]

            # Tokenize data
            encodings = self.tokenizer(
                texts, truncation=True, padding=True, max_length=512
            )

            # Create dataset
            class SentimentDataset(Dataset):
                def __init__(self, encodings, labels):
                    self.encodings = encodings
                    self.labels = labels

                def __getitem__(self, idx):
                    item = {
                        key: torch.tensor(val[idx])
                        for key, val in self.encodings.items()
                    }
                    item["labels"] = torch.tensor(self.labels[idx])
                    return item

                def __len__(self):
                    return len(self.labels)

            dataset = SentimentDataset(encodings, labels)

            # Training arguments
            training_args = TrainingArguments(
                output_dir="./sentiment_model",
                num_train_epochs=3,
                per_device_train_batch_size=8,
                per_device_eval_batch_size=8,
                warmup_steps=100,
                weight_decay=0.01,
                logging_dir="./logs",
                logging_steps=10,
                save_steps=500,
            )

            # Create trainer and fine-tune
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=dataset,
            )

            trainer.train()

            print(f"{Fore.GREEN}✓ Model fine-tuning completed!{Style.RESET_ALL}")
            return True

        except Exception as e:
            print(f"Error during fine-tuning: {e}")
            return False

    def sentiment_to_label(self, sentiment):
        """Convert sentiment string to label index"""
        sentiment_map = {"negative": 0, "neutral": 1, "positive": 2}
        return sentiment_map.get(sentiment, 1)

    def run_labeling_session(self):
        """Run infinite labeling session with model-assisted labeling"""
        print(
            f"{Fore.CYAN}Starting infinite sentiment labeling session...{Style.RESET_ALL}"
        )
        print(
            f"{Fore.CYAN}You can label texts in batches and fine-tune the model as you go!{Style.RESET_ALL}"
        )

        total_labeled = 0
        total_skipped = 0

        while True:
            # Ask for batch size
            while True:
                try:
                    batch_size_input = input(
                        "\nHow many texts to sample for this batch? (default: 10, 0 to exit): "
                    ).strip()
                    if not batch_size_input:
                        batch_size = 10
                        break
                    batch_size = int(batch_size_input)
                    if batch_size == 0:
                        print("Exiting labeling session...")
                        return
                    if batch_size > 0:
                        break
                    else:
                        print(
                            f"{Fore.RED}Please enter a positive number.{Style.RESET_ALL}"
                        )
                except ValueError:
                    print(f"{Fore.RED}Please enter a valid number.{Style.RESET_ALL}")

            # Get random texts
            texts = self.get_random_texts(batch_size)
            if not texts:
                print(f"{Fore.YELLOW}No texts available for labeling.{Style.RESET_ALL}")
                continue

            batch_labeled = 0
            batch_skipped = 0

            for i, text_data in enumerate(texts, 1):
                print(
                    f"\n{Fore.CYAN}Progress: {i}/{len(texts)} (Batch) | Total labeled: {total_labeled}{Style.RESET_ALL}"
                )

                # Display and get sentiment
                sentiment = self.display_text_and_prompt(text_data)

                if sentiment == "exit":
                    print("Exiting labeling session...")
                    return
                elif sentiment == "skip":
                    batch_skipped += 1
                    print(f"{Fore.YELLOW}Skipped this text.{Style.RESET_ALL}")
                    continue
                elif sentiment == "finetune":
                    self.finetune_model()
                    # Continue with current text after fine-tuning
                    sentiment = self.display_text_and_prompt(text_data)
                    if sentiment in ["positive", "negative", "neutral"]:
                        if self.save_sentiment_label(text_data, sentiment):
                            batch_labeled += 1
                    continue
                else:
                    # Save the sentiment
                    if self.save_sentiment_label(text_data, sentiment):
                        batch_labeled += 1

            total_labeled += batch_labeled
            total_skipped += batch_skipped

            # Show batch statistics
            print(f"\n{Fore.GREEN}Batch completed!{Style.RESET_ALL}")
            print(
                f"{Fore.WHITE}Batch labeled: {Fore.GREEN}{batch_labeled}{Style.RESET_ALL}"
            )
            print(
                f"{Fore.WHITE}Batch skipped: {Fore.YELLOW}{batch_skipped}{Style.RESET_ALL}"
            )
            self.get_labeling_stats()

            # Ask if user wants to continue
            continue_choice = (
                input("\nContinue labeling? (y/n, default: y): ").strip().lower()
            )
            if continue_choice in ["n", "no"]:
                break

    def cleanup(self):
        """Close MongoDB connection"""
        if hasattr(self, "client"):
            self.client.close()
            print("MongoDB connection closed.")


def main():
    """Main function to run the sentiment labeling tool"""
    print(f"{Fore.CYAN}Sentiment Labeling Tool with Model Assistance{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'=' * 50}{Style.RESET_ALL}")

    # Initialize labeler
    labeler = SentimentLabeler()

    try:
        # Show current statistics
        labeler.get_labeling_stats()

        # Start infinite labeling session
        labeler.run_labeling_session()

    except KeyboardInterrupt:
        print(f"\n\n{Fore.RED}Labeling interrupted by user.{Style.RESET_ALL}")
    except Exception as e:
        print(f"Unexpected error: {e}")
    finally:
        labeler.cleanup()


def test_connection():
    """Test MongoDB connection and collections"""
    try:
        labeler = SentimentLabeler()
        print(f"{Fore.CYAN}Testing MongoDB connection...{Style.RESET_ALL}")

        # Test source collection
        source_count = labeler.source_collection.count_documents({})
        print(
            f"{Fore.WHITE}Documents in augmented_split: {Fore.YELLOW}{source_count}{Style.RESET_ALL}"
        )

        # Test target collection
        target_count = labeler.target_collection.count_documents({})
        print(
            f"{Fore.WHITE}Documents in sentiment_dataset: {Fore.YELLOW}{target_count}{Style.RESET_ALL}"
        )

        # Test random sampling
        test_texts = labeler.get_random_texts(5)
        print(
            f"{Fore.GREEN}Successfully sampled {len(test_texts)} texts{Style.RESET_ALL}"
        )

        # Test model prediction
        if test_texts:
            test_text = test_texts[0]["text"]
            prediction = labeler.get_model_prediction(test_text)
            print(
                f"{Fore.GREEN}Model prediction test: {prediction['label']} (confidence: {prediction['confidence']:.3f}){Style.RESET_ALL}"
            )

        labeler.cleanup()
        print(f"{Fore.GREEN}✓ Connection test completed successfully!{Style.RESET_ALL}")

    except Exception as e:
        print(f"{Fore.RED}Connection test failed: {e}{Style.RESET_ALL}")


if __name__ == "__main__":
    # Check for test mode
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        test_connection()
    else:
        main()
