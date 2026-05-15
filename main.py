import os
import sys

from dotenv import load_dotenv

from rag.pipeline import RAGPipeline


def main():
    load_dotenv()

    if not os.environ.get("DEEPSEEK_API_KEY"):
        print(
            "Error: DEEPSEEK_API_KEY not found. "
            "Create a .env file with DEEPSEEK_API_KEY=your_key",
            file=sys.stderr,
        )
        sys.exit(1)

    pipeline = RAGPipeline(data_dir="data/documents")

    # Inline query with --query or as first argument for one-shot usage.
    query_arg = None
    if len(sys.argv) > 1:
        if sys.argv[1] == "--query" and len(sys.argv) > 2:
            query_arg = sys.argv[2]
        else:
            query_arg = " ".join(sys.argv[1:])

    if query_arg:
        try:
            pipeline._ensure_indexed()
        except Exception as e:
            print(f"Error initializing: {e}", file=sys.stderr)
            sys.exit(1)
        print(pipeline.ask(query_arg))
        return

    try:
        pipeline._ensure_indexed()
    except Exception as e:
        print(f"Error initializing: {e}", file=sys.stderr)
        sys.exit(1)

    print("\nAsk a question about the research papers (type ':quit' to exit)\n")

    while True:
        try:
            query = input(">>> ")
        except EOFError:
            break

        if query.strip().lower() in (":quit", ":q", "exit", "quit"):
            break

        if not query.strip():
            continue

        answer = pipeline.ask(query)
        print(answer)
        print()


if __name__ == "__main__":
    main()
