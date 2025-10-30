"""
Adaptive RAG integration for ChainRAG.
Uses ChainRAG's sentence graph for document retrieval instead of separate documents.

This module bridges Adaptive RAG's tree-based query decomposition with ChainRAG's
sentence graph structure, combining the best of both approaches.
"""

import sys
import os
from pathlib import Path

# Add parent directory to path to import adaptive_rag
sys.path.insert(0, str(Path(__file__).parent.parent))

from adaptive_rag import AdaptiveRAG, QueryNode
from sentence_graph import construct_entity_graph, split_into_sentences
from LLM import CustomEmbeddings
import numpy as np
import networkx as nx
from typing import List, Dict, Any


class ChainAdaptiveRAG(AdaptiveRAG):
    """
    Adaptive RAG that works with ChainRAG's sentence graph.

    Main differences from base AdaptiveRAG:
    - Uses sentence graph instead of separate documents
    - Each "document" is a sentence from the graph
    - Retrieval uses graph neighbors + embedding similarity
    - Leverages ChainRAG's caching and entity extraction
    """

    def __init__(self, text: str, api_key: str, dataset_name: str = "musique",
                 max_tokens=2000, top_k=3, decompose_temp=0.7, answer_temp=0.3,
                 use_cache=True, text_id="default", max_depth=5,
                 strict_single_doc=False, enable_replan=True, similarity_threshold=0.85,
                 use_sentence_rewriting=True):
        """
        Initialize with a single text document (ChainRAG style).

        Args:
            text: Single document text (will be split into sentences)
            api_key: API key for LLM and embeddings
            dataset_name: Dataset name for caching
            max_tokens: Maximum tokens for LLM generation
            top_k: Number of top sentences to retrieve
            decompose_temp: Temperature for question decomposition
            answer_temp: Temperature for answer generation
            use_cache: Whether to cache embeddings
            text_id: Unique identifier for this text (for caching)
            max_depth: Maximum decomposition depth (default: 5)
            strict_single_doc: Enforce single-document citation per answer (default: False)
            enable_replan: Allow re-planning when stuck (default: True)
            similarity_threshold: Threshold for loop detection (default: 0.85)
            use_sentence_rewriting: Whether to rewrite sentences for independence (default: True)
        """
        self.api_key = api_key
        self.dataset_name = dataset_name
        self.use_cache = use_cache
        self.text_id = text_id

        print(f"Building sentence graph for text_id: {text_id}...")

        # Build sentence graph (ChainRAG's approach)
        # Split text into sentences with optional rewriting for independence
        self.sentences = split_into_sentences(text, api_key=api_key, use_rewriting=use_sentence_rewriting)
        self.sentence_embeddings, self.sentence_graph, self.high_tfidf_entities = \
            construct_entity_graph(
                self.sentences,
                api_key,
                dataset_name=dataset_name,
                text_id=text_id,
                use_cache=use_cache
            )

        print(f"Sentence graph built: {len(self.sentences)} sentences, "
              f"{self.sentence_graph.number_of_edges()} edges")

        # Convert sentences to "documents" for AdaptiveRAG interface
        documents = [
            {'id': f'sent_{i}', 'text': sent}
            for i, sent in enumerate(self.sentences)
        ]

        # Initialize parent AdaptiveRAG with sentence-documents
        super().__init__(
            documents,
            max_tokens=max_tokens,
            top_k=top_k,
            decompose_temp=decompose_temp,
            answer_temp=answer_temp,
            auto_index=False,  # We'll use our own embeddings from sentence graph
            max_depth=max_depth,
            strict_single_doc=strict_single_doc,
            enable_replan=enable_replan,
            similarity_threshold=similarity_threshold
        )

        # Override embeddings with ChainRAG's sentence embeddings
        self.doc_embeddings = np.array(self.sentence_embeddings)

        print(f"ChainAdaptiveRAG initialized with {len(documents)} sentence-documents\n")

    def retrieve(self, query, top_k=None):
        """
        Override retrieval to use ChainRAG's graph-based approach.

        Strategy:
        1. Get top-k sentences by embedding similarity (initial retrieval)
        2. Expand with graph neighbors (ChainRAG's key innovation)
        3. Return combined set for comprehensive context

        Args:
            query: Query string
            top_k: Number of documents to retrieve (uses self.top_k if None)

        Returns:
            List of document dicts with 'id', 'text', and 'score' keys
        """
        if top_k is None:
            top_k = self.top_k
        top_k=7
        # Step 1: Use parent class's embedding-based retrieval
        initial_docs = super().retrieve(query, top_k=top_k)

        # Step 2: Expand with graph neighbors (ChainRAG's approach)
        expanded_sentences = set()

        # Take top 3 sentences for graph expansion
        for doc in initial_docs[:min(7, len(initial_docs))]:
            # Extract sentence index from document ID
            sent_idx = int(doc['id'].split('_')[1])

            # Get 1-hop neighbors from sentence graph
            try:
                ego_graph = nx.ego_graph(self.sentence_graph, sent_idx, radius=1)
                for node in ego_graph.nodes():
                    if node < len(self.sentences):  # Boundary check
                        expanded_sentences.add(node)
            except Exception as e:
                print(f"Warning: Error expanding graph neighbors: {e}")
                continue

        # Step 3: Convert expanded sentence indices to documents
        expanded_docs = []
        for sent_idx in expanded_sentences:
            expanded_docs.append({
                'id': f'sent_{sent_idx}',
                'text': self.sentences[sent_idx],
                'score': 1.0  # Uniform score for graph neighbors
            })

        # Step 4: Combine and deduplicate (preserve initial retrieval order/scores)
        seen_ids = set()
        combined_docs = []

        # Add initial docs first (they have relevance scores)
        for doc in initial_docs:
            if doc['id'] not in seen_ids:
                combined_docs.append(doc)
                seen_ids.add(doc['id'])

        # Add expanded docs
        for doc in expanded_docs:
            if doc['id'] not in seen_ids:
                combined_docs.append(doc)
                seen_ids.add(doc['id'])

        # Return top documents (expanded set for better coverage)
        return combined_docs[:top_k * 2]  # Return 2x for graph-expanded context


def create_chain_adaptive_rag(context: str, api_key: str, dataset_name: str = "musique",
                               text_id: str = "default", use_cache: bool = True,
                               max_tokens: int = 2000, top_k: int = 3,
                               max_depth: int = 5, strict_single_doc: bool = False,
                               enable_replan: bool = True, similarity_threshold: float = 0.85,
                               use_sentence_rewriting: bool = True) -> ChainAdaptiveRAG:
    """
    Factory function to create a ChainAdaptiveRAG instance.

    Args:
        context: Document text to process
        api_key: API key for LLM
        dataset_name: Dataset name for caching
        text_id: Unique identifier for this text
        use_cache: Whether to use cached embeddings
        max_tokens: Maximum tokens for LLM generation
        top_k: Number of sentences to retrieve
        max_depth: Maximum decomposition depth (default: 5)
        strict_single_doc: Enforce single-document citation per answer (default: False)
        enable_replan: Allow re-planning when stuck (default: True)
        similarity_threshold: Threshold for loop detection (default: 0.85)
        use_sentence_rewriting: Whether to rewrite sentences for independence (default: True)

    Returns:
        ChainAdaptiveRAG instance ready to answer questions
    """
    return ChainAdaptiveRAG(
        text=context,
        api_key=api_key,
        dataset_name=dataset_name,
        max_tokens=max_tokens,
        top_k=top_k,
        use_cache=use_cache,
        text_id=text_id,
        max_depth=max_depth,
        strict_single_doc=strict_single_doc,
        enable_replan=enable_replan,
        similarity_threshold=similarity_threshold,
        use_sentence_rewriting=use_sentence_rewriting
    )
