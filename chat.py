from langchain_ollama import OllamaLLM
from langchain.prompts import ChatPromptTemplate

llm = OllamaLLM(model="tinyllama")

question = "What is the irrigation schedule for rice at tillering stage in Maharashtra?"

template = """You are a helpful agriculture assistant.
Answer the question based ONLY on the provided context.
If the answer is not in the context, say you don't know.
Context: {context}
Question: {question}"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | llm
