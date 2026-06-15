"""
RAG Pipeline: Load a PDF, answer questions about it.
Using Claude API + HuggingFace embeddings (free).
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

# Load your resume
pdf_path = "Zhe_Meng_Resume_DS_2026_v2.pdf"
if not os.path.exists(pdf_path):
    print(f"Error: {pdf_path} not found.")
    exit(1)

print("Loading PDF...")
loader = PyPDFLoader(pdf_path)
documents = loader.load()
print(f"Loaded {len(documents)} pages")

print("Splitting into chunks...")
splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_docs = splitter.split_documents(documents)
print(f"Created {len(split_docs)} chunks")

print("Creating embeddings and vector store...")
embeddings = HuggingFaceEmbeddings()
vector_store = FAISS.from_documents(split_docs, embeddings)
print("Vector store created")

print("Setting up RAG chain...")
llm = ChatAnthropic(model="claude-3-5-haiku-20241022")
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

template = """Use the following pieces of context to answer the question. If you don't know the answer, just say you don't know.

Context:
{context}

Question: {question}

Answer:"""

prompt = PromptTemplate(template=template, input_variables=["context", "question"])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
)

print("\n" + "="*60)
print("RAG Pipeline Ready!")
print("="*60)
print("Ask questions about the resume. Type 'quit' to exit.\n")

while True:
    question = input("Your question: ").strip()
    if question.lower() == "quit":
        break
    
    if not question:
        continue
    
    result = chain.invoke(question)
    print(f"\nAnswer: {result.content}\n")

print("Goodbye!")
