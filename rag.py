import os

#LangChain Imports
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain



#LOAD PDF
pdf_path = "sample.pdf"   # your PDF name

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print(f"✅ Loaded {len(documents)} pages")

#SPLIT INTO CHUNKS
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

docs = splitter.split_documents(documents)

print(f"✅ Created {len(docs)} chunks")

#EMBEDDINGS (LOCAL)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

#VECTOR DATABASE (FAISS)
vectorstore = FAISS.from_documents(docs, embeddings)

retriever = vectorstore.as_retriever()

#LOCAL LLM (OLLAMA)
llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

#PROMPT TEMPLATE
prompt = ChatPromptTemplate.from_template("""
Answer the question using ONLY the provided context.

Context:
{context}

Question:
{input}

Answer:
""")

#CREATE RAG CHAIN
document_chain = create_stuff_documents_chain(llm, prompt)

qa_chain = create_retrieval_chain(retriever, document_chain)

print("\n✅ PDF RAG Chatbot Ready!")
print("Type 'exit' to quit.\n")

#CHAT LOOP
while True:
    query = input("Ask a question: ")
    if query.lower() == "exit":
        break
    response = qa_chain.invoke({"input": query})
    print("\n🤖 Answer:")
    print(response["answer"])
    print("\n" + "-"*50 + "\n")