import numpy as np
import chromadb
import pandas as pd
from pypdf import PdfReader


def project_embeddings(embeddings, umap_transform):
    # Takes high-dimensional vectors and maps them to 2D using a trained UMAP model.
    # Used to visualise where queries and documents land in embedding space.
    # Input:  array of shape (N, 384)
    # Output: array of shape (N, 2)
    projected_embeddings = umap_transform.transform(embeddings)
    return projected_embeddings


def word_wrap(text, width=87):
    # Breaks a long string into lines of at most `width` characters.
    # Useful for printing retrieved chunks in a readable way.
    return "\n".join([text[i : i + width] for i in range(0, len(text), width)])
