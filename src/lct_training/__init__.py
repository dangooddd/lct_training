from .config import MONGO_HOST, MONGO_PORT
from pymongo import MongoClient

mongo_client = MongoClient(MONGO_HOST, MONGO_PORT)
