from helper_utils import project_embeddings, word_wrap
from pypdf import PdfReader
import numpy as np
import umap
import os
from openai import OpenAI
from dotenv import load_dotenv

# Load the OPENAI_API_KEY from the .env file
load_dotenv()
openai_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=openai_key)


# ============================================================
# STEP 1: PDF LOADING
# Opens the PDF and pulls out text from every page as a list of strings.
# Blank pages are skipped.
# Example: pdf_texts[0] → "To our shareholders: This past year..."
# ============================================================
reader = PdfReader("data/microsoft-annual-report.pdf")
pdf_texts = [p.extract_text().strip() for p in reader.pages]
pdf_texts = [text for text in pdf_texts if text]  # remove blank pages


# ============================================================
# STEP 2: CHARACTER CHUNKING
# The full PDF text is split into ~1000 character pieces.
# It tries to split on paragraph breaks first, then newlines, then sentences.
# Example: len(character_split_texts) → ~300 chunks
# ============================================================
from langchain_text_splitters import RecursiveCharacterTextSplitter

character_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ". ", " ", ""],
    chunk_size=1000,    # max characters per chunk
    chunk_overlap=0     # no shared text between chunks
)
character_split_texts = character_splitter.split_text("\n\n".join(pdf_texts))


# ============================================================
# STEP 3: TOKEN CHUNKING
# Each character chunk is further split so it fits within 256 tokens —
# the max the SentenceTransformer embedding model can handle at once.
# Example: len(token_split_texts) → ~500 smaller chunks
# ============================================================
from langchain_text_splitters import SentenceTransformersTokenTextSplitter

token_splitter = SentenceTransformersTokenTextSplitter(
    chunk_overlap=0,
    tokens_per_chunk=256
)
token_split_texts = []
for text in character_split_texts:
    token_split_texts += token_splitter.split_text(text)


# ============================================================
# STEP 4: EMBEDDING + STORING IN CHROMADB
# Each text chunk is converted to a 384-number vector (embedding)
# that captures its meaning. All vectors are stored in ChromaDB
# so we can search for the most similar ones later.
# Example embedding: [0.104, -0.032, 0.087, ..., 0.051]  (384 numbers)
# ============================================================
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

embedding_function = SentenceTransformerEmbeddingFunction()

chroma_client = chromadb.Client()
chroma_collection = chroma_client.create_collection(
    "microsoft-collection",
    embedding_function=embedding_function
)

ids = [str(i) for i in range(len(token_split_texts))]
chroma_collection.add(ids=ids, documents=token_split_texts)
# chroma_collection.count() → ~500 stored chunks


# ============================================================
# STEP 5: MULTI-QUERY EXPANSION  ← KEY DIFFERENCE FROM HyDE
# Instead of writing a fake answer, we ask GPT to generate up to 5
# *related questions* that cover different angles of the same topic.
# This way, we search the database 6 times (original + 5 sub-questions)
# and cast a much wider net across the embedding space.
#
# Example input:
#   "What details can you provide about the factors that led to revenue growth?"
#
# Example output (5 sub-questions):
#   "What were the primary product segments driving revenue?"
#   "How did cloud computing services contribute to revenue growth?"
#   "What geographic markets showed the strongest revenue increase?"
#   "How did acquisitions affect Microsoft's overall revenue?"
#   "What role did subscription services play in revenue expansion?"
# ============================================================
def generate_multi_query(query, model="gpt-3.5-turbo"):
    # Ask GPT for up to 5 related single-topic questions about the same subject
    prompt = """
    You are a knowledgeable financial research assistant.
    Your users are inquiring about an annual report.
    For the given question, propose up to five related questions to assist them in finding the information they need.
    Provide concise, single-topic questions (without compounding sentences) that cover various aspects of the topic.
    Ensure each question is complete and directly related to the original inquiry.
    List each question on a separate line without numbering.
    """
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": query},
    ]
    response = client.chat.completions.create(model=model, messages=messages)
    content = response.choices[0].message.content
    content = content.split("\n")   # each line becomes one question in a list
    return content

original_query = "What details can you provide about the factors that led to revenue growth?"
aug_queries = generate_multi_query(original_query)

# Print the expanded questions so you can see what GPT generated
for query in aug_queries:
    print("\n", query)


# ============================================================
# STEP 6: BUILD JOINT QUERY LIST
# We put the original question first, then append the 5 sub-questions.
# ChromaDB can accept a *list* of queries and runs all searches at once.
#
# Example joint_query (6 strings total):
# [
#   "What details can you provide about the factors that led to revenue growth?",
#   "What were the primary product segments driving revenue?",
#   "How did cloud computing services contribute to revenue growth?",
#   ...
# ]
# ============================================================
joint_query = [original_query] + aug_queries


# ============================================================
# STEP 7: RETRIEVE TOP-5 CHUNKS PER QUERY
# ChromaDB runs all 6 queries at once and returns the 5 closest chunks
# for each one. Total raw results: 6 × 5 = 30 documents.
#
# results["documents"] → list of 6 lists, each containing 5 text strings
# results["embeddings"] → list of 6 lists, each containing 5 vectors
# ============================================================
results = chroma_collection.query(
    query_texts=joint_query,        # list of 6 queries
    n_results=5,                    # top 5 per query
    include=["documents", "embeddings"]
)
retrieved_documents = results["documents"]  # shape: 6 × 5 documents


# ============================================================
# STEP 8: DEDUPLICATE
# Because 6 queries search the same database, the same chunk can
# appear in multiple results. We use a Python set to keep only unique ones.
#
# Input:  30 documents (may have repeats)
# Output: ~10–20 unique document strings
# ============================================================
unique_documents = set()
for documents in retrieved_documents:      # loop over 6 query result groups
    for document in documents:             # loop over 5 docs per group
        unique_documents.add(document)     # set automatically drops duplicates


# ============================================================
# STEP 9: UMAP PROJECTION
# Squash all 384-dim embeddings down to 2D (x, y) for plotting.
# We project:
#   - All ~500 database chunks
#   - The original query
#   - All 6 queries (original + 5 expanded)
#   - All 30 retrieved chunks
# ============================================================
embeddings = chroma_collection.get(include=["embeddings"])["embeddings"]
umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)

original_query_embedding   = embedding_function([original_query])
augmented_query_embeddings = embedding_function(joint_query)   # embeds all 6 at once

project_original_query    = project_embeddings(original_query_embedding, umap_transform)
# shape → (1, 2)
project_augmented_queries = project_embeddings(augmented_query_embeddings, umap_transform)
# shape → (6, 2) — one 2D point per query

# Flatten the 6×5 retrieved embeddings into one list of 30 vectors
retrieved_embeddings  = results["embeddings"]
result_embeddings     = [item for sublist in retrieved_embeddings for item in sublist]
projected_result_embeddings = project_embeddings(result_embeddings, umap_transform)
# shape → (30, 2)


# ============================================================
# STEP 10: SCATTER PLOT
# Same 4-layer plot as expansion_answer.py, but now orange Xs are
# MULTIPLE points (one per sub-query) — you can see them fan out
# across the embedding space, pulling chunks from many regions.
#
# Gray dots (s=10)            → all ~500 PDF chunks (full database)
# Orange X markers (s=150)   → all 6 query embeddings
# Green open circles (s=100) → all 30 retrieved chunks
# Red X (s=150)              → original query only (highlighted separately)
#
# Key insight: orange Xs spread across the plot and green circles
# appear near each one — much broader coverage than a single query.
# ============================================================
import matplotlib.pyplot as plt

plt.figure()
plt.scatter(
    projected_dataset_embeddings[:, 0],
    projected_dataset_embeddings[:, 1],
    s=10, color="gray"
)
plt.scatter(
    project_augmented_queries[:, 0],   # all 6 query points
    project_augmented_queries[:, 1],
    s=150, marker="X", color="orange"
)
plt.scatter(
    projected_result_embeddings[:, 0],  # all 30 retrieved docs
    projected_result_embeddings[:, 1],
    s=100, facecolors="none", edgecolors="g"
)
plt.scatter(
    project_original_query[:, 0],       # original query only
    project_original_query[:, 1],
    s=150, marker="X", color="r"
)

plt.gca().set_aspect("equal", "datalim")
plt.title(f"{original_query}")
plt.axis("off")
plt.show()
