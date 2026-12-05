# Retrieval-Augmented Generation and the Model Context Protocol

## What is RAG?

Retrieval-Augmented Generation (RAG) is a technique for grounding a large
language model in your own documents. Instead of relying only on what the
model memorised during training, a RAG system first retrieves the most
relevant passages from a knowledge base and then gives those passages to the
model as context. The model answers using the retrieved evidence, which
reduces hallucination and lets it answer questions about private or recent
information it was never trained on.

A typical RAG pipeline has three stages: ingestion, retrieval, and
generation. During ingestion, documents are loaded, cleaned, and split into
chunks. Each chunk is embedded into a vector and stored in a vector database
such as ChromaDB. During retrieval, the user's question is embedded the same
way and the nearest chunks are fetched. During generation, the question and
the retrieved chunks are passed to the language model, which writes an
answer and cites the chunks it used.

## What is MCP?

The Model Context Protocol (MCP) is an open standard for connecting AI
assistants to external tools and data sources. An MCP server exposes tools,
resources, and prompts over a standard interface, and any MCP client — such
as Claude Desktop or Cursor — can call those tools without custom
integration code. In this project, the MCP server will expose tools to
search the knowledge base, ingest new documents, and list the documents
already indexed.

## Why combine them?

RAG gives an assistant knowledge. MCP gives that knowledge a standard door
that any AI assistant can walk through. Together, they turn a pile of PDFs
into a shared, queryable memory that many different tools can use.
