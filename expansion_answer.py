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
# This keeps each chunk readable and not cut mid-word.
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
# STEP 5: HyDE — HYPOTHETICAL DOCUMENT EMBEDDING
# Instead of searching with the raw question, we first ask GPT to
# write a *fake answer* as if it came from an annual report.
# Then we search using that fake answer — this gets us closer to
# real answer-like chunks in the database.
#
# Example input query:
#   "What was the total profit for the year, and how does it compare to the previous year?"
#
# Example hypothetical answer GPT returns:
#   "In fiscal year 2023, net income was $72.4 billion,
#    a 3% increase compared to $70.1 billion in fiscal year 2022."
# ============================================================
def augment_query_generated(query, model="gpt-3.5-turbo"):
    # Ask GPT to write a sample answer that would appear in an annual report
    prompt = """You are a helpful expert financial research assistant.
   Provide an example answer to the given question, that might be found in a document like an annual report."""
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": query},
    ]
    response = client.chat.completions.create(model=model, messages=messages)
    return response.choices[0].message.content

original_query = "What was the total profit for the year, and how does it compare to the previous year?"
hypothetical_answer = augment_query_generated(original_query)


# ============================================================
# STEP 6: BUILD JOINT QUERY
# We glue the original question + the fake answer together into one string.
# Embedding this combined text lands the search vector between a "question"
# and an "answer" in vector space — making it easier to find relevant chunks.
#
# Example joint_query:
#   "What was the total profit...? Net income was $72.4 billion, a 3% increase..."
# ============================================================
joint_query = f"{original_query} {hypothetical_answer}"


# ============================================================
# STEP 7: RETRIEVE TOP-5 CHUNKS FROM CHROMADB
# ChromaDB embeds joint_query and finds the 5 stored chunks whose
# vectors are closest (most similar in meaning).
# We also fetch the raw embeddings so we can plot them in the next step.
#
# Example retrieved_documents[0]:
#   "Net income for fiscal year 2023 was $72,361 million compared to
#    $72,738 million in fiscal year 2022..."
# ============================================================
results = chroma_collection.query(
    query_texts=joint_query,
    n_results=5,
    include=["documents", "embeddings"]  # also grab vectors for the plot
)
retrieved_documents = results["documents"][0]   # 5 text strings
retrieved_embeddings = results["embeddings"][0] # 5 vectors (384-dim each)


# ============================================================
# STEP 8: UMAP PROJECTION
# UMAP squashes 384-dimensional vectors down to 2D (x, y) so we
# can draw them on a scatter plot and see how they cluster.
#
# Input:  array of shape (500, 384)
# Output: array of shape (500, 2)
# ============================================================
embeddings = chroma_collection.get(include=["embeddings"])["embeddings"]

umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)

# Project the query and retrieved doc embeddings into the same 2D space
original_query_embedding  = embedding_function([original_query])
augmented_query_embedding = embedding_function([joint_query])

projected_original_query_embedding  = project_embeddings(original_query_embedding, umap_transform)
projected_augmented_query_embedding = project_embeddings(augmented_query_embedding, umap_transform)
projected_retrieved_embeddings      = project_embeddings(retrieved_embeddings, umap_transform)


# ============================================================
# STEP 9: SCATTER PLOT
# Draws all chunks + the query positions in 2D to show how HyDE works.
#
# Gray dots (s=10)           → all ~500 PDF chunks in the database
# Green open circles (s=100) → the 5 chunks that were retrieved
# Red X (s=150)              → where the original question lands
# Orange X (s=150)           → where the HyDE joint query lands
#
# Key insight: the orange X is usually closer to the green circles
# than the red X, proving that the fake-answer trick helps retrieval.
# ============================================================
import matplotlib.pyplot as plt

plt.figure()
plt.scatter(projected_dataset_embeddings[:, 0],           projected_dataset_embeddings[:, 1],           s=10,  color="gray")
plt.scatter(projected_retrieved_embeddings[:, 0],         projected_retrieved_embeddings[:, 1],         s=100, facecolors="none", edgecolors="g")
plt.scatter(projected_original_query_embedding[:, 0],     projected_original_query_embedding[:, 1],     s=150, marker="X", color="r")
plt.scatter(projected_augmented_query_embedding[:, 0],    projected_augmented_query_embedding[:, 1],    s=150, marker="X", color="orange")

plt.gca().set_aspect("equal", "datalim")
plt.title(f"{original_query}")
plt.axis("off")
plt.show()
