# Advanced RAG — HyDE & Multi-Query Expansion

Two techniques that make RAG (Retrieval-Augmented Generation) smarter than a plain keyword search.
Both files work on the same Microsoft Annual Report PDF and use ChromaDB + SentenceTransformers for storage and retrieval.

---

## The Problem with Basic RAG

In plain RAG you embed the user's question and search for similar chunks.
But questions and answers live in **different parts of vector space** — a question like
*"What was the profit?"* looks nothing like *"Net income was $72 billion"* to an embedding model.
Both techniques below fix this in different ways.

---

## File 1 — `expansion_answer.py` (HyDE)

### What is HyDE?
**HyDE = Hypothetical Document Embedding.**
Instead of searching with the raw question, you first ask GPT to write a *fake answer*
as if it came from the document, then search using that fake answer.

### Why does this help?
The fake answer uses the same vocabulary and style as the real document.
Its embedding lands much closer to actual answer chunks in vector space,
so the retrieval is far more accurate.

### How it works — step by step

```
User question
    │
    ▼
GPT writes a fake answer
(sounds like it came from the annual report)
    │
    ▼
question + fake answer  ──►  embed as one string  ──►  search ChromaDB
                                                              │
                                                    Top 5 matching chunks
```

### Example

**Question:**
> "What was the total profit for the year, and how does it compare to the previous year?"

**Fake answer GPT generates (never shown to the user):**
> "In fiscal year 2023, net income was $72.4 billion, a 3% increase compared to $70.1 billion in fiscal year 2022."

**What gets searched:**
> "What was the total profit for the year...? In fiscal year 2023, net income was $72.4 billion, a 3% increase..."

This combined string now sounds like an answer, so ChromaDB pulls back chunks that
also sound like answers — which is exactly what we want.

### When to use HyDE
- Your question is very specific and needs a precise, narrow answer
- The document uses formal/technical language (annual reports, legal docs, research papers)
- You want a single focused result, not broad coverage

---

## File 2 — `expansion_query.py` (Multi-Query Expansion)

### What is Multi-Query Expansion?
Instead of writing a fake answer, you ask GPT to generate **5 related sub-questions**
that cover different angles of the same topic.
You then run all 6 searches (original + 5 sub-questions) at once and combine the results.

### Why does this help?
One question only pulls chunks from one region of the embedding space.
Five related questions fan out and pull chunks from **five different regions**,
giving much broader and more complete coverage of the topic.

### How it works — step by step

```
User question
    │
    ▼
GPT generates 5 related sub-questions
    │
    ▼
[original + 5 sub-questions]  ──►  6 searches in ChromaDB
                                          │
                              6 × 5 = 30 raw chunks retrieved
                                          │
                                   deduplicate (set)
                                          │
                               ~10–20 unique relevant chunks
```

### Example

**Question:**
> "What details can you provide about the factors that led to revenue growth?"

**5 sub-questions GPT generates:**
1. What were the primary product segments driving revenue?
2. How did cloud computing services contribute to revenue growth?
3. What geographic markets showed the strongest revenue increase?
4. How did acquisitions affect Microsoft's overall revenue?
5. What role did subscription services play in revenue expansion?

**Total searches run:** 6 (original + 5 above)
**Raw chunks retrieved:** 30 (6 searches × 5 results each)
**After deduplication:** ~14 unique chunks covering all angles

### When to use Multi-Query Expansion
- Your question is broad and has many sub-topics
- You want complete coverage, not just one angle
- You're doing research where missing a relevant chunk is costly

---

## HyDE vs Multi-Query — Quick Comparison

| | HyDE (`expansion_answer.py`) | Multi-Query (`expansion_query.py`) |
|---|---|---|
| **Approach** | Writes a fake answer, searches with it | Generates 5 sub-questions, runs 6 searches |
| **Best for** | Specific, precise questions | Broad, multi-faceted questions |
| **Search calls** | 1 | 6 |
| **Results** | Top 5 chunks | Up to 30 chunks (deduplicated to ~15) |
| **GPT prompt** | "Write an answer like from an annual report" | "Write 5 related questions about this topic" |

---

## How the Scatter Plot Works

Both files end with a 2D scatter plot that lets you **see** whether the technique worked.

| Color | What it represents |
|---|---|
| Gray dots | Every chunk in the database (~500 total) |
| Green circles | The chunks that were retrieved |
| Red X | Where the original question lands in vector space |
| Orange X | Where the augmented query lands (HyDE: joint string / Multi-Query: all 6 queries) |

**What to look for:**
- In HyDE: the orange X should be visibly closer to the green circles than the red X
- In Multi-Query: the orange Xs should fan out across the plot, with green circles near each one

If you see that pattern, the technique is working.

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/your-username/advance-rag.git
cd advance-rag

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your OpenAI API key
# Create a .env file in the project root:
echo 'OPENAI_API_KEY="your-key-here"' > .env

# 5. Add the PDF
# Place the Microsoft Annual Report PDF at:
#   data/microsoft-annual-report.pdf
```

## Run

```bash
# HyDE — specific questions, narrow retrieval
python expansion_answer.py

# Multi-Query — broad questions, wide retrieval
python expansion_query.py
```

---

## Project Structure

```
advance-rag/
├── expansion_answer.py   # HyDE: fake-answer trick for precise retrieval
├── expansion_query.py    # Multi-query: 5 sub-questions for broad retrieval
├── helper_utils.py       # project_embeddings() and word_wrap() helpers
├── requirements.txt      # Python dependencies
├── data/                 # Put your PDF here (not committed — too large)
└── .env                  # Your OpenAI API key (not committed — keep private)
```
