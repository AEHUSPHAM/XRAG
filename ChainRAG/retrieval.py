from typing import List, Dict, Any, Tuple, Set
import numpy as np
import networkx as nx
from sentence_graph import (
    construct_entity_graph,
    split_into_sentences,
    decompose_question,
)
from LLM import custom_llm, CustomEmbeddings
import torch
import json
import argparse
from tqdm import tqdm
import time
from datetime import datetime
from FlagEmbedding import FlagReranker
import os
from pathlib import Path
from utils import (
    load_dataset, 
    append_result, 
    DATASETS,
    logger
)

# Global configuration
API_KEY = "AIzaSyAsjglEObZm1mhVHH4euMI86-L0F9BZ-E4"  # Configure your API key here


# Initialize reranker
try:
    reranker = FlagReranker(
    model_name_or_path="BAAI/bge-reranker-large",
    use_fp16=True # Set to False when using CPU
)
    print("Reranker initialized successfully")
except Exception as e:
    print(f"Error initializing reranker: {str(e)}")
    reranker = None

# Global counters for statistics
llm_counter = 0
context_length_total = 0
processing_time_total = 0
total_questions = 0

class QuestionPlanner:
    """
    Main class for planning and executing multi-hop question answering.
    Handles sentence graph construction, question decomposition, and context retrieval.
    """
    
    def __init__(self, api_key: str, dataset_name: str, use_cache: bool = True,
                 use_reasoning_steps: bool = False, max_retries: int = 3,
                 use_sentence_rewriting: bool = True):
        """
        Initialize the QuestionPlanner with API key and dataset configuration.

        Args:
            api_key: API key for LLM and embedding models
            dataset_name: Name of the dataset being used
            use_cache: Whether to use cached embeddings
            use_reasoning_steps: Whether to use step-by-step reasoning with single-doc citations
            max_retries: Maximum number of retrieval retries before replanning
            use_sentence_rewriting: Whether to rewrite sentences for independence (resolves pronouns/references)
        """
        self.api_key = api_key
        self.embeddings = CustomEmbeddings(api_key)
        self.dataset_name = dataset_name
        self.use_cache = use_cache
        self.use_reasoning_steps = use_reasoning_steps
        self.max_retries = max_retries
        self.use_sentence_rewriting = use_sentence_rewriting
        self.clear_graph()
        mode = "reasoning-steps" if use_reasoning_steps else "standard"
        print(f"Initializing QuestionPlanner, dataset: {dataset_name}, cache: {'enabled' if use_cache else 'disabled'}, mode: {mode}, sentence_rewriting: {'enabled' if use_sentence_rewriting else 'disabled'}")
    
    def clear_graph(self):
        """Reset all graph-related data structures"""
        self.similarity_matrix = None
        self.sentence_graph = None
        self.high_tfidf_entities = None
        self.sentences = None
        self.sentence_embeddings = None
    
    def build_graph(self, text: str, text_id: str = "default") -> None:
        """
        Build a sentence graph from the given text.

        Args:
            text: Input text document
            text_id: Unique identifier for caching
        """
        # Split text into sentences with optional rewriting for independence
        self.sentences = split_into_sentences(text, api_key=self.api_key, use_rewriting=self.use_sentence_rewriting)
        self.sentence_embeddings, self.sentence_graph, self.high_tfidf_entities = construct_entity_graph(
            self.sentences,
            self.api_key,
            dataset_name=self.dataset_name,
            text_id=text_id,
            use_cache=self.use_cache
        )

    def get_n_hop_neighbors(self, sentence: str, n_hops: int = 1) -> Set[str]:
        """
        Get sentences that are n-hops away from the given sentence in the graph.
        
        Args:
            sentence: Source sentence
            n_hops: Maximum number of hops in the graph
            
        Returns:
            Set of neighboring sentences
        """
        try:
            sent_idx = self.sentences.index(sentence)
            neighbors = set()
            
            # Get subgraph containing nodes within n_hops of the source
            ego_graph = nx.ego_graph(self.sentence_graph, sent_idx, radius=n_hops)
            
            # Collect all sentences in the subgraph (excluding the source)
            for node in ego_graph.nodes():
                if node != sent_idx:
                    neighbors.add(self.sentences[node])
                    
            return neighbors
            
        except Exception as e:
            print(f"Error getting neighbor sentences: {str(e)}")
            return set()
    
    def analyze_with_context(self, sub_question: str, context_sentences: List[str]) -> Dict[str, Any]:
        """
        Create an analysis object with a sub-question and its context.
        
        Args:
            sub_question: The sub-question
            context_sentences: Retrieved context sentences
            
        Returns:
            Dictionary with sub-question and retrieved context
        """
        return {
            "sub_question": sub_question,
            "retrieved_context": context_sentences
        }
    
    def force_answer(self, sub_question: str, context_sentences: List[str]) -> str:
        """
        Generate a concise answer to a sub-question based on provided context.

        Args:
            sub_question: Question to answer
            context_sentences: Context information for answering

        Returns:
            Generated answer as a string
        """
        prompt = """Based on the given context, you must provide an answer with fewest words to the question.
        Only give me the answer and do not output any other words.

        Context: {context}
        Question: {question}

        Provide your best possible answer:"""

        try:
            global llm_counter
            llm_counter += 1
            response = custom_llm(prompt.format(
                context=" ".join(context_sentences),
                question=sub_question
            ), self.api_key)
            return response.strip()

        except Exception as e:
            print(f"Error forcing answer: {str(e)}")
            return "Unable to provide an answer due to error"

    def answer_with_reasoning_steps(self, sub_question: str, context_sentences: List[str],
                                     previous_context: str = "") -> Dict[str, Any]:
        """
        Answer a sub-question with step-by-step reasoning where each step cites exactly 1 document.

        Args:
            sub_question: Question to answer
            context_sentences: Retrieved context sentences
            previous_context: Previous Q&A pairs for context

        Returns:
            Dictionary with:
                - can_answer: bool (True if can provide accurate step-by-step reasoning)
                - reasoning_steps: list of {step, cited_from} dicts
                - final_answer: str (the answer based on reasoning steps)
                - needs_replan: bool (True if need to replan decomposition)
                - replan_reason: str (reason for replanning)
        """
        from adaptive_prompt import get_reasoning_steps_prompt

        # Format context with document IDs (like ChainRAG's sentence indexing)
        context_with_ids = "\n\n".join([
            f"Document sent_{i}: {sent}"
            for i, sent in enumerate(context_sentences)
        ])

        # Prepare previous context if provided
        prev_context_formatted = ""
        if previous_context:
            prev_context_formatted = f"\n\nPrevious context:\n{previous_context}"

        # Get the prompt
        prompt = get_reasoning_steps_prompt(
            context=context_with_ids,
            query=sub_question,
            previous_context=prev_context_formatted
        )

        try:
            global llm_counter
            llm_counter += 1

            response = custom_llm(prompt, self.api_key)

            # Parse JSON response
            try:
                result = json.loads(response.strip())
            except json.JSONDecodeError:
                # Try to extract JSON from markdown code blocks
                import re
                json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group(1))
                else:
                    # Fallback: cannot parse
                    print(f"Warning: Could not parse JSON response for reasoning steps")
                    return {
                        "can_answer": False,
                        "reasoning_steps": [],
                        "final_answer": "",
                        "needs_replan": False,
                        "replan_reason": "Failed to parse LLM response"
                    }

            # Validate and return
            return {
                "can_answer": result.get("can_answer", False),
                "reasoning_steps": result.get("reasoning_steps", []),
                "final_answer": result.get("final_answer", ""),
                "needs_replan": result.get("needs_replan", False),
                "replan_reason": result.get("replan_reason", "")
            }

        except Exception as e:
            print(f"Error generating answer with reasoning steps: {str(e)}")
            return {
                "can_answer": False,
                "reasoning_steps": [],
                "final_answer": "",
                "needs_replan": False,
                "replan_reason": f"Error: {str(e)}"
            }
    
    def process_sub_question_with_retry(self, sub_question: str, modified_sub_q: str,
                                         previous_context: str = "") -> Dict[str, Any]:
        """
        Process a sub-question with retry and replanning logic.

        Args:
            sub_question: Original sub-question
            modified_sub_q: Modified self-contained version
            previous_context: Previous Q&A context

        Returns:
            Dictionary with answer, context, reasoning_steps (if applicable), and status
        """
        from adaptive_prompt import get_replan_prompt

        retry_count = 0
        k = 7  # Initial retrieval count

        while retry_count <= self.max_retries:
            try:
                # Retrieve context with increasing k on retries
                top_sentences = self.find_top_k_sentences(modified_sub_q, k=k)
                context = [sent for _, sent in top_sentences]

                # Add previous context if applicable
                prev_ans_context = []
                if previous_context and any(ref in sub_question.lower() for ref in
                                           ["previous", "before", "earlier", "last", "first"]):
                    prev_ans_context = [previous_context]

                full_context = context + prev_ans_context

                if self.use_reasoning_steps:
                    # Use new reasoning-steps approach
                    result = self.answer_with_reasoning_steps(
                        modified_sub_q,
                        full_context,
                        previous_context=previous_context if previous_context else ""
                    )

                    if result["can_answer"]:
                        # Success!
                        print(f"  ✓ Answered with {len(result['reasoning_steps'])} reasoning steps (retry {retry_count})")
                        return {
                            "answer": result["final_answer"],
                            "context": full_context,
                            "reasoning_steps": result["reasoning_steps"],
                            "success": True,
                            "replan_triggered": False
                        }

                    # Check if needs replan
                    if result["needs_replan"] and retry_count >= self.max_retries:
                        print(f"  ⚠ Replan needed: {result['replan_reason']}")
                        # Trigger replanning
                        replan_result = self.trigger_replan(
                            modified_sub_q,
                            [modified_sub_q],
                            [result["replan_reason"]],
                            f"Retrieved {len(context)} sentences across {retry_count + 1} attempts"
                        )

                        if replan_result and replan_result.get("sub_queries"):
                            print(f"  → Replanning generated {len(replan_result['sub_queries'])} new sub-queries")
                            return {
                                "answer": "",
                                "context": full_context,
                                "reasoning_steps": [],
                                "success": False,
                                "replan_triggered": True,
                                "new_sub_queries": replan_result["sub_queries"]
                            }

                    # Retry with more context
                    retry_count += 1
                    k += 2  # Increase retrieval count
                    print(f"  ⚠ Cannot answer, retrying ({retry_count}/{self.max_retries}) with k={k}")

                    # Expand with graph neighbors on retry
                    if retry_count > 1:
                        extended_context = []
                        for _, sent in top_sentences[:3]:
                            neighbors = self.get_n_hop_neighbors(sent, n_hops=1)
                            extended_context.extend(neighbors)

                        if extended_context:
                            sorted_extended = self.sort_context(modified_sub_q, extended_context)
                            context.extend(sorted_extended[:5])

                else:
                    # Use standard approach (existing logic)
                    can_answer = self.can_answer_question(modified_sub_q, full_context)

                    if not can_answer and retry_count < self.max_retries:
                        # Expand with graph neighbors
                        extended_context = []
                        for _, sent in top_sentences[:3]:
                            neighbors = self.get_n_hop_neighbors(sent, n_hops=1)
                            extended_context.extend(neighbors)

                        if extended_context:
                            sorted_extended = self.sort_context(modified_sub_q, extended_context)
                            context.extend(sorted_extended[:5])
                            full_context = context + prev_ans_context

                    # Generate answer
                    answer = self.force_answer(modified_sub_q, full_context)

                    return {
                        "answer": answer,
                        "context": full_context,
                        "reasoning_steps": [],
                        "success": True,
                        "replan_triggered": False
                    }

            except Exception as e:
                print(f"  ⚠ Error on retry {retry_count}: {str(e)}")
                retry_count += 1
                k += 2

        # Max retries exhausted
        print(f"  ✗ Max retries ({self.max_retries}) exhausted, answering with available context")
        top_sentences = self.find_top_k_sentences(modified_sub_q, k=k)
        context = [sent for _, sent in top_sentences]
        answer = self.force_answer(modified_sub_q, context)

        return {
            "answer": answer,
            "context": context,
            "reasoning_steps": [],
            "success": False,
            "replan_triggered": False
        }

    def trigger_replan(self, original_query: str, attempted_queries: List[str],
                       failed_reasons: List[str], retrieved_context_summary: str) -> Dict[str, Any]:
        """
        Trigger replanning when stuck.

        Args:
            original_query: The original query
            attempted_queries: List of queries that were attempted
            failed_reasons: Why they failed
            retrieved_context_summary: Summary of retrieved context

        Returns:
            Dictionary with new sub-queries and strategy
        """
        from adaptive_prompt import get_replan_prompt

        prompt = get_replan_prompt(
            original_query,
            attempted_queries,
            failed_reasons,
            retrieved_context_summary
        )

        try:
            global llm_counter
            llm_counter += 1

            response = custom_llm(prompt, self.api_key)

            # Parse JSON
            try:
                result = json.loads(response.strip())
            except json.JSONDecodeError:
                import re
                json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group(1))
                else:
                    print(f"  ⚠ Could not parse replan response")
                    return {}

            return result

        except Exception as e:
            print(f"  ⚠ Error during replanning: {str(e)}")
            return {}

    def answer_original_question(self, question: str, sub_results: List[Dict]) -> Dict[str, str]:
        """
        Generate a final answer to the original question using two methods:
        1) Using sub-question answers (with reasoning steps if available)
        2) Using all reasoning steps flattened OR all retrieved context directly

        Args:
            question: Original question
            sub_results: List of sub-question results with answers and context

        Returns:
            Dictionary with two answer versions
        """
        # Check if we're using reasoning steps mode
        has_reasoning_steps = any('reasoning_steps' in result and result.get('reasoning_steps')
                                   for result in sub_results)

        if has_reasoning_steps:
            # Mode 1: With sub-questions structure (hierarchical reasoning)
            prompt_with_subq = """Based on the following structured reasoning, use the fewest words possible to answer the original question.
            Only give me the answer and do not output any other words.

            Original Question: {original_question}

            Structured reasoning:
            {sub_answers}

            Provide the shortest possible answer:"""

            # Prepare text with reasoning steps for each sub-question
            sub_answers_parts = []
            for result in sub_results:
                parts = [f"Sub-question: {result['sub_question']}"]

                if result.get('reasoning_steps'):
                    parts.append("Reasoning steps:")
                    for i, step in enumerate(result['reasoning_steps'], 1):
                        parts.append(f"  {i}. {step['step']} (cited from: {step['cited_from']})")

                parts.append(f"Answer: {result['answer']}\n")
                sub_answers_parts.append("\n".join(parts))

            sub_answers_text = "\n".join(sub_answers_parts)

        else:
            # Standard mode (no reasoning steps)
            prompt_with_subq = """Based on the answers to the sub-questions, use the fewest words possible to answer the original question.
            Only give me the answer and do not output any other words.
            Original Question: {original_question}
            Sub-questions and their answers:
            {sub_answers}
            Provide the shortest possible answer:"""

            # Prepare text for sub-question answers
            sub_answers_text = "\n".join([
                f"Sub-question: {result['sub_question']}\nAnswer: {result['answer']}"
                for result in sub_results
            ])
        
        try:
            global llm_counter
            llm_counter += 2  # Count both LLM calls

            # Generate answer using sub-question structure
            answer_with_subq = custom_llm(prompt_with_subq.format(
                original_question=question,
                sub_answers=sub_answers_text
            ), self.api_key).strip()

            # Generate answer without sub-question structure (using all context directly)
            all_contexts = []
            for result in sub_results:
                all_contexts.extend(result['context'])

            unique_contexts = list(dict.fromkeys(all_contexts))
            sorted_contexts = self.sort_context(question, unique_contexts)

            prompt_with_context = """Based on the following context, use the fewest words possible to answer the original question.
            Only give me the answer and do not output any other words.
            Context: {context}
            Question: {question}

            Answer:"""

            answer_without_subq = custom_llm(prompt_with_context.format(
                context="\n".join(sorted_contexts),
                question=question
            ), self.api_key).strip()

            return {
                "answer_with_subquestions": answer_with_subq,
                "answer_without_subquestions": answer_without_subq,
            }

        except Exception as e:
            print(f"Error generating final answer: {str(e)}")
            return {
                "answer_with_subquestions": "Unable to provide an answer due to error",
                "answer_without_subquestions": "Unable to provide an answer due to error",
            }
            
    def sort_context(self, question: str, context_sentences: List[str]) -> List[str]:
        """
        Sort context sentences by relevance to the question using reranker.
        
        Args:
            question: Query question
            context_sentences: List of context sentences to sort
            
        Returns:
            Sorted list of context sentences by relevance
        """
        if not context_sentences:
            return []
            
        try:
            if reranker is None:
                return context_sentences
                
            # Create pairs of [question, sentence] for reranking
            pairs = [[question, sent] for sent in context_sentences]
            scores = reranker.compute_score(pairs)
            
            # Sort by relevance score (descending)
            scored_sentences = list(zip(scores, context_sentences))
            scored_sentences.sort(reverse=True)
            return [sent for _, sent in scored_sentences]
        except Exception as e:
            print(f"Error sorting context: {str(e)}")
            return context_sentences
            
    def plan(self, text: str, question: str) -> Dict[str, Any]:
        """
        Main planning function for answering a question.
        Decomposes question, retrieves context, and generates answers.
        
        Args:
            text: Document text
            question: Original question
            
        Returns:
            Dictionary with detailed results including sub-questions, context, and answers
        """
        # Build graph if not already built
        if self.sentence_embeddings is None:
            self.build_graph(text)
        
        global llm_counter, context_length_total  
        llm_counter += 1  # Count decomposition call
        
        # Decompose the question into sub-questions
        sub_questions = decompose_question(question, self.api_key)
        sub_results = []
        previous_answers = {}  
        previous_context_summary = None  
        
        # Process each sub-question sequentially
        for i, sub_q in enumerate(sub_questions):
            try:
                modified_sub_q = sub_q
                
                # Check if sub-question contains references to previous answers
                for prev_q, prev_ans in previous_answers.items():
                    if any(ref in sub_q.lower() for ref in ["this", "that", "the", "these", "those", "it", "they", "he", "she","his","her","its","their"]):
                        # Ask LLM if this question refers to previous answers
                        should_replace = custom_llm(f"""
                        Previous question: {prev_q}
                        Previous answer: {prev_ans}
                        Current question: {sub_q}
                        Does the current question refer to the answer of the previous question? Answer yes or no.
                        """, self.api_key).strip().lower()
                        
                        llm_counter += 1
                        if should_replace == "yes":
                            # Rewrite question to be self-contained
                            modified_sub_q = custom_llm(f"""
                            Rewrite the following question to be self-contained by replacing pronouns or references with the actual entities they refer to.
                            Previous question: {prev_q}
                            Previous answer: {prev_ans}
                            Current question: {sub_q}
                            Rewritten question:
                            """, self.api_key).strip()
                            llm_counter += 1
                            break
                
                # Use different processing logic based on mode
                if self.use_reasoning_steps:
                    # Use new reasoning-steps mode with retry/replan
                    print(f"\n  Processing sub-question {i+1}/{len(sub_questions)}: {modified_sub_q}")
                    result = self.process_sub_question_with_retry(
                        sub_q,
                        modified_sub_q,
                        previous_context=previous_context_summary or ""
                    )

                    context_length_total += len(result["context"])

                    # Store results for this sub-question
                    sub_result = {
                        "sub_question": sub_q,
                        "modified_sub_question": modified_sub_q,
                        "context": result["context"],
                        "answer": result["answer"],
                        "reasoning_steps": result.get("reasoning_steps", [])
                    }

                    # Handle replanning if triggered
                    if result.get("replan_triggered") and result.get("new_sub_queries"):
                        print(f"  → Replacing remaining sub-questions with replanned queries")
                        # Replace remaining sub-questions with new ones from replan
                        sub_questions = sub_questions[:i+1] + result["new_sub_queries"]

                else:
                    # Original ChainRAG logic
                    # Retrieve initial context for the sub-question
                    top_sentences = self.find_top_k_sentences(modified_sub_q, k=7)

                    context = [sent for _, sent in top_sentences]
                    context_length_total += len(context)

                    # Add previous context if question refers to previous information
                    prev_ans_context = []
                    if previous_context_summary and any(ref in sub_q.lower() for ref in ["previous", "before", "earlier", "last", "first"]):
                        prev_ans_context = [previous_context_summary]

                    # Check if current context is sufficient to answer the question
                    can_answer = self.can_answer_question(modified_sub_q, context + prev_ans_context)

                    # If not, expand context with graph neighbors
                    if not can_answer:
                        context_length_total += len(prev_ans_context)
                        extended_context = []
                        for _, sent in top_sentences[:3]:
                            neighbors = self.get_n_hop_neighbors(sent, n_hops=1)
                            extended_context.extend(neighbors)

                        if extended_context:
                            sorted_extended = self.sort_context(modified_sub_q, extended_context)
                            context.extend(sorted_extended[:5])
                            context_length_total += 5

                    # Generate answer for this sub-question
                    answer = self.force_answer(modified_sub_q, context + prev_ans_context)

                    # Store results for this sub-question
                    sub_result = {
                        "sub_question": sub_q,
                        "modified_sub_question": modified_sub_q,
                        "context": context + prev_ans_context,
                        "answer": answer
                    }
                
                sub_results.append(sub_result)
                previous_answers[sub_q] = sub_result["answer"]
                
                # Update context summary for next sub-question
                if not previous_context_summary:
                    previous_context_summary = f"For the question '{sub_q}', the answer is: {sub_result['answer']}"
                else:
                    previous_context_summary += f" For the question '{sub_q}', the answer is: {sub_result['answer']}"
                
            except Exception as e:
                print(f"Error processing sub-question: {str(e)}")
                sub_results.append({
                    "sub_question": sub_q,
                    "modified_sub_question": sub_q,
                    "context": [],
                    "answer": "Unable to process this sub-question due to error"
                })
        
        # Generate final answers to the original question
        final_answers = self.answer_original_question(question, sub_results)
        
        return {
            "original_question": question,
            "sub_questions": sub_questions,
            "sub_results": sub_results,
            "final_answer_with_subquestions": final_answers["answer_with_subquestions"],
            "final_answer_without_subquestions": final_answers["answer_without_subquestions"]
        }
        
    def sort_section(self, question: str, sentences: List[Tuple[float, str]], k: int) -> List[Tuple[float, str]]:
        """
        Sort sentences by relevance to the question using reranker.
        
        Args:
            question: Query question
            sentences: List of (score, sentence) tuples
            k: Number of top sentences to return
            
        Returns:
            List of top-k (score, sentence) tuples sorted by relevance
        """
        try:
            start_time = time.time()
            pairs = [[question, sent] for _, sent in sentences]
            scores = reranker.compute_score(pairs)
            scored_sentences = [(score, sent) for score, (_, sent) in zip(scores, sentences)]
            scored_sentences.sort(reverse=True)
            return scored_sentences[:k]
        except KeyboardInterrupt:
            if hasattr(reranker, 'stop_self_pool'):
                reranker.stop_self_pool()
            raise
        except Exception as e:
            print(f"Error sorting sentences: {str(e)}")
            return sentences[:k]

    def find_top_k_sentences(self, question: str, k: int) -> List[Tuple[float, str]]:
        """
        Find the top-k most relevant sentences for a question.
        Uses embedding similarity followed by reranker for better results.
        
        Args:
            question: Query question
            k: Number of sentences to retrieve
            
        Returns:
            List of (score, sentence) tuples for top-k sentences
        """
        # Get embedding for the question
        q_embedding = np.array(self.embeddings.embed_query(question))
        q_norm = np.linalg.norm(q_embedding)
        
        if q_norm == 0:
            print(f"Warning: Query vector norm is zero: {question}")
            return [(0, s) for s in self.sentences[:k]]
        
        # Calculate similarity between question and all sentences
        sentence_scores = []
        for sent_idx, sent_embedding in enumerate(self.sentence_embeddings):
            try:
                sent_norm = np.linalg.norm(sent_embedding)
                if sent_norm == 0:
                    similarity = 0
                else:
                    # Cosine similarity calculation
                    similarity = np.dot(q_embedding, sent_embedding) / (q_norm * sent_norm)
                
                sentence = self.sentences[sent_idx]
                sentence_scores.append((similarity, sentence))
            except Exception as e:
                print(f"Error processing sentence: {str(e)}")
                sentence_scores.append((0, self.sentences[sent_idx]))
        
        # Sort by similarity score (first round)
        sentence_scores.sort(reverse=True)
        k1 = min(100, len(sentence_scores))
        top_100_sentences = sentence_scores[:k1]
        
        # Rerank using neural reranker (second round)
        return self.sort_section(question, top_100_sentences, k)

    def can_answer_question(self, question: str, context_sentences: List[str]) -> bool:
        """
        Check if the given context contains enough information to answer the question.
        
        Args:
            question: Query question
            context_sentences: List of context sentences
            
        Returns:
            Boolean indicating whether the question can be answered
        """
        prompt = """Based on the following context, can you answer the question? 
        Please respond with 'yes' or 'no' only.
        
        Question: {question}
        Context: {context}
        
        Can you answer the question based on this context? (yes/no):"""
        
        try:
            response = custom_llm(prompt.format(
                question=question,
                context="\n".join(context_sentences)
            ), self.api_key).strip().lower()
            
            return "yes" in response
            
        except Exception as e:
            print(f"Error checking if question can be answered: {str(e)}")
            return False


def chain_rag(dataset_name: str, use_cache: bool = True,
               use_reasoning_steps: bool = False, max_retries: int = 3,
               use_sentence_rewriting: bool = True):
    """
    Execute ChainRAG algorithm

    Args:
        dataset_name: Dataset name
        use_cache: Whether to use cache
        use_reasoning_steps: Whether to use step-by-step reasoning with single-doc citations
        max_retries: Maximum number of retrieval retries before replanning
        use_sentence_rewriting: Whether to rewrite sentences for independence
    """
    global llm_counter, API_KEY, total_questions, context_length_total, processing_time_total

    # Setup output directories with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_suffix = "_reasoning_steps" if use_reasoning_steps else ""
    output_dir = Path("processed_data") / f"{dataset_name}{mode_suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"results_{timestamp}.jsonl"

    # Initialize planner and load dataset
    planner = QuestionPlanner(API_KEY, dataset_name, use_cache,
                              use_reasoning_steps=use_reasoning_steps,
                              max_retries=max_retries,
                              use_sentence_rewriting=use_sentence_rewriting)
    print(f"Output will be saved to: {output_file}")
    data = load_dataset(dataset_name)
    total_questions = len(data)
    
    # Process each question with progress bar
    progress_bar = tqdm(data, desc="Processing questions", unit="question")
    for idx, item in enumerate(progress_bar):
        question = item["question"]
        context = item["context"]
        expected_answer = item["expected_answer"]
        
        text_id = f"question_{idx}"
        
        progress_bar.set_description(f"Question {idx+1}/{len(data)}")
        
        start_time = time.time()
        
        # Reset counter for this question
        question_llm_counter = 0
        question_context_length = 0
        
        try:
            # Build graph and plan for this question
            planner.clear_graph()
            planner.build_graph(context, text_id)
            
            # Record initial counter
            initial_llm_counter = llm_counter
            
            # Execute the multi-hop reasoning process
            result = planner.plan(context, question)
            
            # Calculate statistics for this question
            question_llm_counter = llm_counter - initial_llm_counter
            
            # Calculate context length
            for sub_result in result["sub_results"]:
                question_context_length += len(sub_result["context"])
            
            end_time = time.time()
            question_processing_time = end_time - start_time
            
            # Update totals
            processing_time_total += question_processing_time
            
            # Update progress bar with statistics
            progress_bar.set_postfix({
                "LLM calls": question_llm_counter, 
                "Context len": question_context_length,
                "Time": f"{question_processing_time:.2f}s"
            })
            
            # Prepare output for this question
            output = {
                "question_id": idx,
                "question": question,
                "expected_answer": expected_answer,
                "answer_with_subquestions": result["final_answer_with_subquestions"],
                "answer_without_subquestions": result["final_answer_without_subquestions"],
                "sub_questions": result["sub_questions"],
                "total_context_words": question_context_length,
                "llm_calls": question_llm_counter,
                "processing_time": question_processing_time
            }

            # Add reasoning steps if using that mode
            if planner.use_reasoning_steps and "sub_results" in result:
                output["sub_results_with_reasoning"] = [
                    {
                        "sub_question": sub_res.get("sub_question", ""),
                        "answer": sub_res.get("answer", ""),
                        "reasoning_steps": sub_res.get("reasoning_steps", [])
                    }
                    for sub_res in result["sub_results"]
                ]
            
            # Save results
            append_result(output, str(output_file))
            
        except Exception as e:
            print(f"Error processing question {idx}: {str(e)}")
            
            end_time = time.time()
            question_processing_time = end_time - start_time
            processing_time_total += question_processing_time
            
            # Save error information
            error_output = {
                "question_id": idx,
                "question": question,
                "expected_answer": expected_answer,
                "error": str(e),
                "llm_calls": llm_counter - initial_llm_counter,
                "processing_time": question_processing_time
            }
            
            append_result(error_output, str(output_file))
    
    # Print summary statistics
    if total_questions > 0:
        avg_llm_calls = llm_counter / total_questions
        avg_context_length = context_length_total / total_questions
        avg_processing_time = processing_time_total / total_questions
        
        print("\n===== PROCESSING SUMMARY =====")
        print(f"Total questions processed: {total_questions}")
        print(f"Average LLM calls per question: {avg_llm_calls:.2f}")
        print(f"Average context length per question: {avg_context_length:.2f}")
        print(f"Average processing time per question: {avg_processing_time:.2f} seconds")
        print("===============================")


def adaptive_chain_rag(dataset_name: str, use_cache: bool = True, max_replans: int = 3,
                        max_depth: int = 5, strict_single_doc: bool = False,
                        enable_replan: bool = True, similarity_threshold: float = 0.85,
                        use_sentence_rewriting: bool = True):
    """
    Execute Adaptive RAG with ChainRAG's sentence graph using DFS traversal.

    Combines:
    - ChainRAG's sentence graph structure and entity extraction
    - Adaptive RAG's tree-based query decomposition with DFS

    Args:
        dataset_name: Dataset name
        use_cache: Whether to use cached embeddings
        max_replans: Maximum replanning attempts per node
        max_depth: Maximum decomposition depth (default: 5)
        strict_single_doc: Enforce single-document citation per answer (default: False)
        enable_replan: Allow re-planning when stuck (default: True)
        similarity_threshold: Threshold for loop detection (default: 0.85)
        use_sentence_rewriting: Whether to rewrite sentences for independence
    """
    from adaptive_retrieval import create_chain_adaptive_rag
    from LLM import get_model_call_stats, reset_model_call_stats

    global API_KEY

    # Setup output directories with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("processed_data") / dataset_name / "adaptive"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"results_{timestamp}.jsonl"

    # Load dataset
    data = load_dataset(dataset_name)
    total_questions = len(data)

    print(f"\n{'='*80}")
    print(f"ADAPTIVE RAG with ChainRAG Sentence Graph (DFS)")
    print(f"{'='*80}")
    print(f"Dataset: {dataset_name}")
    print(f"Total questions: {total_questions}")
    print(f"Traversal: DFS (Depth-First Search)")
    print(f"Max replans: {max_replans}")
    print(f"Max depth: {max_depth}")
    print(f"Strict single-doc: {'enabled' if strict_single_doc else 'disabled'}")
    print(f"Re-planning: {'enabled' if enable_replan else 'disabled'}")
    print(f"Loop detection threshold: {similarity_threshold}")
    print(f"Cache: {'enabled' if use_cache else 'disabled'}")
    print(f"Output: {output_file}")
    print(f"{'='*80}\n")

    # Process each question
    progress_bar = tqdm(data, desc="Processing with Adaptive RAG", unit="question")

    for idx, item in enumerate(progress_bar):
        question = item["question"]
        context = item["context"]
        expected_answer = item["expected_answer"]
        text_id = f"question_{idx}"

        progress_bar.set_description(f"Adaptive RAG {idx+1}/{len(data)}")

        start_time = time.time()

        # Reset model call counters for this question
        reset_model_call_stats()

        try:
            # Create ChainAdaptiveRAG system for this question
            rag = create_chain_adaptive_rag(
                context=context,
                api_key=API_KEY,
                dataset_name=dataset_name,
                text_id=text_id,
                use_cache=use_cache,
                max_tokens=2000,
                top_k=3,
                max_depth=max_depth,
                strict_single_doc=strict_single_doc,
                enable_replan=enable_replan,
                similarity_threshold=similarity_threshold,
                use_sentence_rewriting=use_sentence_rewriting
            )

            # Run adaptive RAG with DFS
            final_answer, graph_structure, final_reasoning, decomposition = \
                rag.answer_question(question, max_replans=max_replans)

            end_time = time.time()
            question_processing_time = end_time - start_time

            # Get model call statistics for this question
            model_stats = get_model_call_stats()

            # Calculate new feature usage statistics from graph nodes
            total_replans = sum(1 for node in graph_structure['nodes'] if node.get('replan_count', 0) > 0)
            max_replan_count = max((node.get('replan_count', 0) for node in graph_structure['nodes']), default=0)
            nodes_with_loop_detection = sum(1 for node in graph_structure['nodes']
                                            if node.get('previous_answer') is not None)

            # Update progress bar
            progress_bar.set_postfix({
                "Nodes": graph_structure['metrics']['total_nodes'],
                "Depth": graph_structure['metrics']['max_depth'],
                "LLM": model_stats['gemini_llm_calls'],
                "Replans": total_replans,
                "Time": f"{question_processing_time:.2f}s"
            })

            # Prepare output with model call statistics
            output = {
                "question_id": idx,
                "question": question,
                "expected_answer": expected_answer,
                "final_answer": final_answer,
                "reasoning": final_reasoning,
                "initial_decomposition": decomposition,
                "graph_metrics": graph_structure['metrics'],
                "graph_nodes": graph_structure['nodes'],
                "graph_edges": graph_structure['edges'],
                "processing_time": question_processing_time,
                "strategy": "dfs",  # Always DFS now
                "model_calls": {
                    "gemini_llm_calls": model_stats['gemini_llm_calls'],
                    "bge_m3_embedding_calls": model_stats['bge_m3_embedding_calls'],
                    "bge_m3_texts_embedded": model_stats['bge_m3_texts_embedded']
                },
                "feature_config": {
                    "strict_single_doc": strict_single_doc,
                    "enable_replan": enable_replan,
                    "similarity_threshold": similarity_threshold,
                    "max_depth": max_depth,
                    "max_replans": max_replans
                },
                "feature_usage": {
                    "total_replans_triggered": total_replans,
                    "max_replan_count_per_node": max_replan_count,
                    "nodes_with_loop_tracking": nodes_with_loop_detection
                }
            }

            # Save result
            append_result(output, str(output_file))

            # Save graph visualizations
            viz_dir = output_dir / f"question_{idx}_viz"
            viz_dir.mkdir(exist_ok=True)

            try:
                rag.visualize_graph(graph_structure, str(viz_dir / "tree.txt"), format='text')
                rag.visualize_graph(graph_structure, str(viz_dir / "graph.json"), format='json')
                rag.visualize_graph(graph_structure, str(viz_dir / "graph.md"), format='mermaid')
            except Exception as e:
                print(f"Warning: Could not save visualizations: {e}")

        except Exception as e:
            print(f"\nError processing question {idx}: {str(e)}")
            import traceback
            traceback.print_exc()

            end_time = time.time()
            question_processing_time = end_time - start_time

            # Save error information
            error_output = {
                "question_id": idx,
                "question": question,
                "expected_answer": expected_answer,
                "error": str(e),
                "processing_time": question_processing_time
            }

            append_result(error_output, str(output_file))

    print(f"\n{'='*80}")
    print(f"ADAPTIVE RAG COMPLETED")
    print(f"{'='*80}")
    print(f"Results saved to: {output_file}")
    print(f"Visualizations saved to: {output_dir / 'question_*_viz'}")
    print(f"{'='*80}\n")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Run ChainRAG or Adaptive RAG algorithm on specified dataset")

    parser.add_argument(
        "--dataset",
        type=str,
        default="musique",
        choices=list(DATASETS.keys()),
        help="Name of dataset to use"
    )

    parser.add_argument(
        "--no_cache",
        action="store_true",
        help="Disable cache (default: cache enabled)"
    )

    parser.add_argument(
        "--method",
        type=str,
        default="chain",
        choices=["chain", "adaptive"],
        help="RAG method to use: 'chain' for original ChainRAG, 'adaptive' for Adaptive RAG with DFS traversal (default: chain)"
    )

    parser.add_argument(
        "--use_reasoning_steps",
        action="store_true",
        help="Enable step-by-step reasoning mode where each step cites exactly 1 document (for ChainRAG, default: disabled)"
    )

    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="Maximum number of retrieval retries before replanning (for ChainRAG with reasoning steps, default: 3)"
    )

    parser.add_argument(
        "--max_replans",
        type=int,
        default=3,
        help="Maximum number of replanning attempts per node in Adaptive RAG (default: 3)"
    )

    parser.add_argument(
        "--max_depth",
        type=int,
        default=5,
        help="Maximum decomposition depth for Adaptive RAG (default: 5)"
    )

    parser.add_argument(
        "--strict_single_doc",
        action="store_true",
        help="Enable strict single-document citation mode (default: disabled)"
    )

    parser.add_argument(
        "--disable_replan",
        action="store_true",
        help="Disable re-planning mechanism (default: re-planning enabled)"
    )

    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=0.85,
        help="Similarity threshold for loop detection (0-1, default: 0.85)"
    )

    parser.add_argument(
        "--no_sentence_rewriting",
        action="store_true",
        help="Disable sentence rewriting for independence. When disabled, sentences may contain pronouns and references that require context from other sentences. (default: rewriting enabled)"
    )

    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    if args.method == "chain":
        # ChainRAG (with optional reasoning steps mode)
        mode_desc = "with reasoning-steps mode" if args.use_reasoning_steps else "standard mode"
        print(f"Running ChainRAG ({mode_desc})...")
        chain_rag(
            dataset_name=args.dataset,
            use_cache=not args.no_cache,
            use_reasoning_steps=args.use_reasoning_steps,
            max_retries=args.max_retries,
            use_sentence_rewriting=not args.no_sentence_rewriting
        )
    elif args.method == "adaptive":
        # Adaptive RAG with sentence graph and DFS
        print("Running Adaptive RAG with ChainRAG sentence graph (DFS)...")
        adaptive_chain_rag(
            dataset_name=args.dataset,
            use_cache=not args.no_cache,
            max_replans=args.max_replans,
            max_depth=args.max_depth,
            strict_single_doc=args.strict_single_doc,
            enable_replan=not args.disable_replan,
            similarity_threshold=args.similarity_threshold,
            use_sentence_rewriting=not args.no_sentence_rewriting
        )
    else:
        print(f"Unknown method: {args.method}")
        exit(1)
