import os

from src.ingest import create_vector_db

from src.query import (
    ask_question,
    chat_history
)


def build_database():

    pdf_path = input(
        "\nEnter PDF path: "
    )

    if not os.path.exists(pdf_path):

        print("\nPDF not found")

        return

    create_vector_db(pdf_path)


def show_memory():

    print("\n" + "=" * 70)
    print("CHAT MEMORY")
    print("=" * 70)

    if len(chat_history) == 0:

        print("\nNo memory available.")

        return

    for item in chat_history:

        print(item)

        print()


def clear_memory():

    chat_history.clear()

    print(
        "\nConversation memory cleared."
    )


def chat():

    print("\nRAG Chat Started")
    print("Type 'exit' to return to menu\n")

    while True:

        question = input(
            "\nQuestion: "
        )

        if question.lower() == "exit":

            print(
                "\nReturning to Main Menu..."
            )

            return

        answer, docs = ask_question(
            question
        )

        print("\n" + "=" * 70)
        print("ANSWER")
        print("=" * 70)

        print(answer)

        print("\n" + "=" * 70)
        print("SOURCES")
        print("=" * 70)

        for i, doc in enumerate(
            docs,
            start=1
        ):

            page = doc.metadata.get(
                "page",
                "Unknown"
            )

            if isinstance(page, int):
                page = page + 1

            print(
                f"Source {i} (Page {page})"
            )

        show_chunks = input(
            "\nShow retrieved chunks? (y/n): "
        )

        if show_chunks.lower() == "y":

            for i, doc in enumerate(
                docs,
                start=1
            ):

                print(
                    "\n" + "-" * 70
                )

                print(
                    f"Chunk {i}"
                )

                print(
                    "-" * 70
                )

                print(
                    doc.page_content[:700]
                )


def main():

    while True:

        print(
            "\n========== PDF RAG =========="
        )

        print("1. Ingest PDF")
        print("2. Ask Questions")
        print("3. Show Memory")
        print("4. Clear Memory")
        print("5. Exit")

        choice = input(
            "\nChoose Option: "
        )

        if choice == "1":

            build_database()

        elif choice == "2":

            chat()

        elif choice == "3":

            show_memory()

        elif choice == "4":

            clear_memory()

        elif choice == "5":

            print(
                "\nExiting Program..."
            )

            break

        else:

            print(
                "\nInvalid Option"
            )


if __name__ == "__main__":

    main()