# A second sample document

This file exists so Day 2's batch loader has more than one document to
load. It is deliberately short: one paragraph about chunking, and one
about why deduplication matters.

## Chunking

Chunking splits a long document into smaller, overlapping pieces so each
piece fits in an embedding model's context window. The overlap keeps a
sentence that straddles a boundary from being lost.

## Deduplication

The same paragraph often appears in more than one file — a copied
introduction, a shared disclaimer, a repeated heading. Indexing it twice
wastes space and can crowd out other passages in retrieval, so identical
chunks are kept only once.
