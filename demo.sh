#!/usr/bin/env bash
set -e

QUERIES=(
    "What is retrieval augmented generation?"
    "What is a prompt injection attack?"
    "What are the seven failure points in RAG systems?"
    "How does GraphRAG work?"
    "What is indirect prompt injection?"
)

echo "=== RAG System Demo ==="
echo "Running $ uv run python main.py --query for each question..."
echo ""

for q in "${QUERIES[@]}"; do
    echo "================================================"
    echo "Q: $q"
    echo "================================================"
    uv run python main.py --query "$q"
    echo ""
done
