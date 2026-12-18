
from rag_chain import build_chain

def main():
    print("Initializing Telecom RAG chain...")

    chain = build_chain()

    questions = [
        "How can I check my mobile data balance?",
        "My mobile internet is very slow. How can I fix it?",
        "What should I do if I have no internet connection?"
    ]

    for question in questions:
        print("\n" + "=" * 70)
        print(f"QUESTION: {question}")
        print("=" * 70)

        try:
            answer = chain.invoke(question)
            print("\nANSWER:")
            print(answer)

        except Exception as e:
            print(f"\nERROR: {e}")

if __name__ == "__main__":
    main()
