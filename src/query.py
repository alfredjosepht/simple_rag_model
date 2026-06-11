from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_chroma import Chroma

from src.config import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    LLM_MODEL,
    CHROMA_DB_DIR
)

chat_history = []


def ask_question(question):

    global chat_history

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY
    )

    db = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings
    )

    print("\nSearching document...")

    docs = db.similarity_search(
        question,
        k=5
    )

    print(
        f"Retrieved {len(docs)} relevant chunks"
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    history = "\n".join(
        chat_history[-10:]
    )

    print("\nMEMORY SENT TO GEMINI:")
    print("-" * 50)

    if history.strip():
        print(history)
    else:
        print("No memory yet.")

    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.2
    )

    prompt = f"""
You are an intelligent document assistant.

Use BOTH:
1. Conversation History
2. Retrieved Document Context

Rules:
- Use document information whenever available.
- Use conversation history for follow-up questions.
- Do not hallucinate.
- If answer is missing in the document,
  clearly say so.

=========================
CONVERSATION HISTORY
=========================

{history}

=========================
DOCUMENT CONTEXT
=========================

{context}

=========================
QUESTION
=========================

{question}

=========================
ANSWER
=========================
"""

    response = llm.invoke(prompt)

    answer = response.content

    chat_history.append(
        f"User: {question}"
    )

    chat_history.append(
        f"Assistant: {answer}"
    )

    return answer, docs