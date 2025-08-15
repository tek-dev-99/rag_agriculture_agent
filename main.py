from chat import chain
from chroma import retriever

question = "water requirement for paddy in kharif?"

context = retriever.invoke(question)

response = chain.invoke({
    "question": question,
    "context": context,
})
print(response)
# if __name__ == "__main__":
#     main()
