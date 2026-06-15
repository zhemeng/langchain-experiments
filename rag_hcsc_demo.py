"""
RAG Pipeline - HCSC Healthcare Scenario Demo
Simulates a healthcare knowledge base retrieval system.
Uses simulated clinical guidelines instead of a PDF.
"""

import os
from dotenv import load_dotenv
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

load_dotenv()

# Simulated healthcare knowledge base (like HCSC would have)
healthcare_docs = """
PATIENT ELIGIBILITY AND COVERAGE GUIDELINES

1. COVERAGE POLICIES
- Emergency services: 100% coverage, no prior authorization needed
- Routine checkups: Covered with copay of $25
- Specialist visits: Require referral, covered at 80% after deductible
- Prescription medications: Covered under formulary, 3-tier copay system

2. NETWORK REQUIREMENTS
- In-network providers: 80% coverage after deductible
- Out-of-network providers: 60% coverage, higher out-of-pocket maximum
- Preventive care: No copay for in-network providers
- Telehealth visits: Covered at same rate as in-person visits

3. PRIOR AUTHORIZATION REQUIREMENTS
- Imaging (MRI, CT scans): Prior authorization required, 5-day processing
- Surgery: Prior authorization required with clinical justification
- Specialty drugs: Prior authorization based on clinical guidelines
- Hospitalization: Notification required within 24 hours

4. CLAIMS PROCESSING
- Standard claims: 30 days processing time
- Electronic claims: 14 days processing time
- Appeals: Must be filed within 180 days of denial
- Expedited appeals: Available for urgent situations

5. NETWORK HOSPITALS
- Partners with 500+ hospitals nationwide
- Preferred hospitals offer 15% additional savings
- Emergency care covered at any licensed facility
- Out-of-state coverage available at negotiated rates

6. PRESCRIPTION DRUG COVERAGE
- Tier 1 (Generic): $10 copay
- Tier 2 (Brand preferred): $35 copay
- Tier 3 (Brand non-preferred): $60 copay
- Specialty drugs: May require prior authorization, higher copays

7. DEDUCTIBLE AND OUT-OF-POCKET
- Individual deductible: $1,500
- Family deductible: $3,000
- Out-of-pocket maximum: $6,500 (individual), $13,000 (family)
- Preventive care waives deductible
"""

print("="*70)
print("HCSC HEALTHCARE RAG PIPELINE DEMO")
print("="*70)
print("\nLoading healthcare knowledge base...")

docs = [Document(page_content=healthcare_docs)]

print("✓ Healthcare knowledge base loaded")

# 2. SPLIT
print("\nSplitting into chunks...")
splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=100)
split_docs = splitter.split_documents(docs)
print(f"✓ Created {len(split_docs)} chunks")

# 3. EMBED
print("\nCreating embeddings and vector store...")
embeddings = HuggingFaceEmbeddings()
vector_store = FAISS.from_documents(split_docs, embeddings)
print("✓ Vector store created")

# 4. RETRIEVE
print("\nSetting up retrieval system...")
llm = ChatAnthropic(model="claude-haiku-4-5-20251001")
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

template = """You are a healthcare customer service representative for HCSC (Health Care Service Corporation).
Use the following coverage guidelines to answer the customer's question accurately.

Guidelines:
{context}

Customer Question: {question}

Answer professionally and clearly, citing specific coverage details when applicable."""

prompt = PromptTemplate(template=template, input_variables=["context", "question"])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
)

print("✓ RAG system ready\n")
print("="*70)
print("HEALTHCARE RAG SYSTEM READY")
print("="*70)
print("\nExample healthcare queries you can ask:")
print("- What is the copay for specialist visits?")
print("- Do I need prior authorization for an MRI?")
print("- What's the out-of-pocket maximum?")
print("- Are telehealth visits covered?")
print("- What's the claims processing time?\n")

while True:
    question = input("Customer question: ").strip()
    if question.lower() == "quit":
        break
    
    if not question:
        continue
    
    print("\nRetrieving relevant guidelines...")
    result = chain.invoke(question)
    print(f"\nAnswer: {result.content}\n")

print("\nThank you for using HCSC RAG System.")
