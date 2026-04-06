# from llama_index.core import (
#     Settings,
#     VectorStoreIndex,
#     StorageContext,
#     load_index_from_storage
# )
# from llama_index.embeddings.gemini import GeminiEmbedding

# from QAWithPDF.data_ingestion import load_data
# from QAWithPDF.model_api import load_model

# import sys
# from exception import customexception
# from logger import logging


# def download_gemini_embedding(model, document):
#     """
#     Downloads and initializes a Gemini Embedding model for vector embeddings.

#     Returns:
#     - query_engine: Query engine for similarity search
#     """
#     try:
#         logging.info("Initializing Gemini embedding model")

#         gemini_embed_model = GeminiEmbedding(
#             model_name="models/embedding-001"
#         )

#         # Replace deprecated ServiceContext with Settings
#         Settings.llm = model
#         Settings.embed_model = gemini_embed_model
#         Settings.chunk_size = 800
#         Settings.chunk_overlap = 20

#         logging.info("Creating VectorStoreIndex")

#         index = VectorStoreIndex.from_documents(document)

#         index.storage_context.persist()

#         logging.info("Creating query engine")

#         query_engine = index.as_query_engine()

#         return query_engine

#     except Exception as e:
#         raise customexception(e, sys)


import os
import sys
from dotenv import load_dotenv

from llama_index.core import (
    Settings,
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage
)

from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

from exception import customexception
from logger import logging

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")


def download_gemini_embedding(model, document):
    """
    Downloads and initializes a Gemini Embedding model for vector embeddings.

    Args:
        model: Loaded LLM model
        document: Loaded document data

    Returns:
        query_engine: Query engine for similarity search
    """
    try:
        logging.info("Initializing Gemini embedding model")

        gemini_embed_model = GoogleGenAIEmbedding(
            model_name="gemini-embedding-001",
            api_key=google_api_key
        )

        Settings.llm = model
        Settings.embed_model = gemini_embed_model
        Settings.chunk_size = 800
        Settings.chunk_overlap = 20

        logging.info("Creating VectorStoreIndex")

        index = VectorStoreIndex.from_documents(document)

        logging.info("Persisting index")

        index.storage_context.persist(persist_dir="./storage")

        logging.info("Creating query engine")

        query_engine = index.as_query_engine()

        return query_engine

    except Exception as e:
        raise customexception(e, sys)