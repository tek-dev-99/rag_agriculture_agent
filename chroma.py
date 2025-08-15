import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.docstore.document import Document
import pandas as pd

df = pd.read_csv("agri_guidelines_india.csv")

db_location = "./db"

db_exists = os.path.exists(db_location)

vectorstore = Chroma(
    collection_name="agri_guidelines",
    embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
    persist_directory=db_location,
)

# def val(row, col):
#     if col not in row or pd.isna(row[col]):
#         return ""
#     return str(row[col]).strip()

if not db_exists:
    print("Creating new vectorstore...")

    documents = []
    ids = []

    for index, row in df.iterrows():
        # Build a retrieval-friendly text block
        agriData = (
            f"Content: {row['content']}\n"
            f"Crop: {row['crop']} | Stage: {row['growth_stage']} | Topic: {row['topic']}\n"
            f"Soil: {row['soil_type']} | Season: {row['season']} | Region: {row['region']}\n"
            f"Water (mm): {row['water_mm']} | Urea (kg/ha): {row['urea_kg_ha']} | NPK: {row['npk_ratio']}\n"
        ).strip()


        # Rich metadata so you can filter later
        # metadata = {
        #     "source": val(row, "source"),
        #     "crop": val(row, "crop"),
        #     "growth_stage": val(row, "growth_stage"),
        #     "topic": val(row, "topic"),
        #     "soil_type": val(row, "soil_type"),
        #     "season": val(row, "season"),
        #     "region": val(row, "region"),
        #     "language": val(row, "language"),
        #     "date_valid_from": val(row, "date_valid_from"),
        #     "date_valid_to": val(row, "date_valid_to"),
        #     "water_mm": val(row, "water_mm"),
        #     "urea_kg_ha": val(row, "urea_kg_ha"),
        #     "npk_ratio": val(row, "npk_ratio"),
        # }


#         metadata = {
#     "source": row["source"],
#     "crop": row["crop"],
#     "growth_stage": row["growth_stage"],
#     "topic": row["topic"],
#     "soil_type": row["soil_type"],
#     "season": row["season"],
#     "region": row["region"],
#     "language": row["language"],
#     "date_valid_from": row["date_valid_from"],
#     "date_valid_to": row["date_valid_to"],
#     "water_mm": row["water_mm"],
#     "urea_kg_ha": row["urea_kg_ha"],
#     "npk_ratio": row["npk_ratio"],
# }


        documents.append(Document(page_content=agriData, metadata={"Agriculture": "agriData"}))
        ids.append(str(index))

    vectorstore.add_documents(documents, ids=ids)
    print("Vectorstore created and persisted at:", db_location)
else:
    print("Vectorstore already exists; using it.")

    
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 15},
)


# question = 'What is the capitla of France?'

# result = retriever.invoke(question)

# print(result)