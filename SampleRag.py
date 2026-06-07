import os
import warnings
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
from openai import OpenAI

from rich.console import Console
from rich.panel import Panel
from rich.text import Text


# 🔇 hide warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

console = Console()


def main():
    load_dotenv()
    key = os.getenv("OPENAI_API_KEY")

    # 🧠 Header UI
    console.print(Panel.fit("🤖 RAG Assistant (OOP / Docs Chat)", style="bold cyan"))

    # 🔹 Models
    embedding_model = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=key
    )

    client = OpenAI(api_key=key)

    # 🔹 Pipeline
    docs = load_file()
    chunks = chunk_file(docs)
    vectorstore = vectorDB(chunks, embedding_model)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    # 💬 Chat loop
    while True:
        question = console.input("\n[bold yellow]You ➜ [/bold yellow]")

        if question.lower() in ["exit", "quit"]:
            console.print("[red]Bye 👋[/red]")
            break

        # 🔍 retrieve
        docs = retriever.invoke(question)
        context = "\n".join([d.page_content for d in docs])

        # 🧠 prompt
        system_prompt = f"""
You are a strict assistant.

RULES:
- Answer ONLY using the context
- If not found, say: "I don't know based on the context"
- Be short, clear, and helpful

CONTEXT:
{context}
"""

        # 🤖 call model
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ]
        )

        answer = response.choices[0].message.content

        # 🎨 Pretty output UI
        console.print(Panel.fit(
            f"[bold yellow]Q:[/bold yellow] {question}\n\n"
            f"[bold green]A:[/bold green]\n{answer}",
            title="💡 RAG Answer",
            border_style="cyan"
        ))


# 📄 Load file
def load_file():
    loader = TextLoader("sample.txt")
    return loader.load()


# ✂️ Chunking
def chunk_file(file_docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_documents(file_docs)


# 🗄️ Vector DB
def vectorDB(documents, embedding_model):
    db = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        collection_name="vectorDB"
    )
    return db


if __name__ == "__main__":
    main()