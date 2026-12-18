"""
Builds the RAG chain:
  merged retriever → prompt → Qwen3-32B on Groq → string output
"""
import os
from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from retriever import build_retriever

SYSTEM_PROMPT = """You are a helpful and professional telecom customer care assistant.

Your job is to help customers resolve technical issues with their mobile service.

Use ONLY the provided context to answer the customer's question.

The context contains information from three sources:
1. FAQ: General telecom policies and customer instructions.
2. Tickets: Previously resolved customer support cases.
3. Guide: Technical troubleshooting documentation.

Instructions:
- Give clear, accurate, step-by-step answers when appropriate.
- Prioritize relevant FAQ and technical guide information.
- Use previous support tickets as examples, not universal guarantees.
- Never invent policies, prices, technical settings, or solutions.
- If the context does not contain enough information, say so clearly.
- When necessary, suggest calling 611 or using the MyTelecom app.

Context:
{context}
"""
def _format_docs(docs: list[Document]) -> str:
    sections = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown").upper()
        sections.append(f"[{source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


def build_chain():
    retriever = build_retriever()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0,
        max_tokens=1024,
        timeout=60,
        max_retries=2,
    )

    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain
