
from retriever import build_retriever

def main():
    print("Initializing retriever...")
    retriever = build_retriever()

    queries = [
        "How can I check my mobile data balance?",
        "What should I do if my internet connection is slow?",
        "How can I resolve a network problem?"
    ]

    for query in queries:
        print("\n" + "=" * 70)
        print(f"QUESTION: {query}")
        print("=" * 70)

        results = retriever.invoke(query)

        print(f"Retrieved documents: {len(results)}")

        for i, doc in enumerate(results, start=1):
            print(f"\n--- Result {i} ---")
            print(f"Source: {doc.metadata.get('source')}")
            print(f"Content: {doc.page_content[:400]}")

if __name__ == "__main__":
    main()
