import os
from dotenv import load_dotenv

load_dotenv() #load all env variables in config.py file
#huggingface automatically gets loaded from above command dont need to tell it specifically in below

class Config:
    ASTRA_DB_API_ENDPOINT=os.getenv("ASTRA_DB_API_ENDPOINT")
    ASTRA_DB_APPLICATION_TOKEN=os.getenv("ASTRA_DB_APPLICATION_TOKEN")
    ASTRA_DB_KEYSPACE=os.getenv("ASTRA_DB_KEYSPACE")
    GROQ_API_KEY=os.getenv("GROQ_API_KEY")
    EMBEDDING_MODEL= "BAAI/bge-base-en-v1.5"
    RAG_MODEL="llama-3.1-8b-instant"