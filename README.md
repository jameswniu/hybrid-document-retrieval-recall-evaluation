# Solutions Engineer: Hybrid Document Retrieval Pipeline with Recall@k Evaluation

## Description
Complete the coding assessment.

## Requirements
- Read N documents as "id|text" lines, then chunk size, then Q queries as "query|k|relevant_ids"
- Chunk documents into fixed-size word windows, preserving the source document id per chunk
- Score chunks with BM25 (k1=1.5, b=0.75) and a term-frequency cosine similarity
- Fuse the two rankings with reciprocal rank fusion and return top-k unique source doc ids
- If relevant ids are provided, print recall@k to 4 decimals; otherwise print ranked doc ids comma-separated
- Handle invalid input (non-positive chunk size, k<=0) with the exact error messages shown in tests

## Setup
1. Install dependencies (if applicable)
2. Run tests to verify your solution
3. Submit your completed code

## Test Cases
4 cases: happy path (keyword recall), edge (no matching terms), error (invalid chunk size), scale (hidden multi-query hybrid ranking)

## Running Tests
- JavaScript/TypeScript: `npm test`
- Python: `pytest`
- Java: `mvn test`
- C#: `dotnet test`
