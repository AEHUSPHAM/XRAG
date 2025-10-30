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

# Configure GPU device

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

# Global list to track all LLM calls and responses
llm_call_history = []

def extract_text_from_response(response):
    """
    Extract text from LLM response (handles both string and dict with thought).

    Args:
        response: LLM response (str or dict)

    Returns:
        str: Extracted text
    """
    if isinstance(response, dict):
        return response.get('text', '')
    return response

def extract_thought_from_response(response):
    """
    Extract thought process from LLM response.

    Args:
        response: LLM response (str or dict)

    Returns:
        str or None: Extracted thought if available
    """
    if isinstance(response, dict) and response.get('has_thought', False):
        return response.get('thought', '')
    return None

def create_llm_history_entry(entry_type, response, **kwargs):
    """
    Create a standardized LLM history entry with thought tracking.

    Args:
        entry_type: Type of LLM call
        response: LLM response (str or dict)
        **kwargs: Additional fields to include

    Returns:
        dict: History entry with text, thought (if available), and other fields
    """
    history_entry = {
        "type": entry_type,
        **kwargs
    }

    # Extract text and thought
    if isinstance(response, dict):
        history_entry["response"] = response.get('text', '')
        thought = response.get('thought', '')
        if thought:
            history_entry["thought"] = thought
            history_entry["has_thought"] = True
    else:
        history_entry["response"] = response

    return history_entry

class QuestionPlanner:
    """
    Main class for planning and executing multi-hop question answering.
    Handles sentence graph construction, question decomposition, and context retrieval.
    """
    
    def __init__(self, api_key: str, dataset_name: str, use_cache: bool = True, use_sentence_rewriting: bool = True, max_replan: int = 3):
        """
        Initialize the QuestionPlanner with API key and dataset configuration.

        Args:
            api_key: API key for LLM and embedding models
            dataset_name: Name of the dataset being used
            use_cache: Whether to use cached embeddings
            use_sentence_rewriting: Whether to rewrite sentences for independence (resolves pronouns/references)
            max_replan: Maximum number of replanning attempts allowed (default: 3)
        """
        self.api_key = api_key
        self.embeddings = CustomEmbeddings(api_key)
        self.dataset_name = dataset_name
        self.use_cache = use_cache
        self.use_sentence_rewriting = use_sentence_rewriting
        self.max_replan = max_replan
        self.clear_graph()
        print(f"Initializing QuestionPlanner, dataset: {dataset_name}, cache: {'enabled' if use_cache else 'disabled'}, sentence_rewriting: {'enabled' if use_sentence_rewriting else 'disabled'}, max_replan: {max_replan}")
    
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
            global llm_counter, llm_call_history
            llm_counter += 1

            formatted_prompt = prompt.format(
                context=" ".join(context_sentences),
                question=sub_question
            )

            response = custom_llm(formatted_prompt, self.api_key)

            # Track this LLM call
            llm_call_history.append(create_llm_history_entry(
                "sub_question_answer",
                response,
                sub_question=sub_question,
                prompt=formatted_prompt
            ))

            return extract_text_from_response(response).strip()

        except Exception as e:
            print(f"Error forcing answer: {str(e)}")
            return "Unable to provide an answer due to error"
    
    def answer_original_question(self, question: str, sub_results: List[Dict]) -> Dict[str, str]:
        """
        Generate a final answer to the original question using two methods:
        1) Using sub-question answers
        2) Using all retrieved context directly
        
        Args:
            question: Original question
            sub_results: List of sub-question results with answers and context
            
        Returns:
            Dictionary with two answer versions
        """
        # Prompt for answering using sub-question results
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
        
        # Collect and deduplicate all context sentences
        all_contexts = []
        for result in sub_results:
            all_contexts.extend(result['context'])
        
        unique_contexts = list(dict.fromkeys(all_contexts))
        sorted_contexts = self.sort_context(question, unique_contexts)
    
        # Prompt for answering using all context directly
        prompt_with_context = """Based on the following context, use the fewest words possible to answer the original question.
        Only give me the answer and do not output any other words.
        Context: {context}
        Question: {question}
        
        Answer:"""
        
        try:
            global llm_counter, llm_call_history
            llm_counter += 2  # Count both LLM calls

            # Generate answer using sub-question answers
            prompt_subq_formatted = prompt_with_subq.format(
                original_question=question,
                sub_answers=sub_answers_text
            )
            response_with_subq = custom_llm(prompt_subq_formatted, self.api_key)
            answer_with_subq = extract_text_from_response(response_with_subq).strip()

            # Track this LLM call
            llm_call_history.append(create_llm_history_entry(
                "final_answer_with_subquestions",
                response_with_subq,
                prompt=prompt_subq_formatted
            ))

            # Generate answer using combined context
            prompt_context_formatted = prompt_with_context.format(
                context="\n".join(sorted_contexts),
                question=question
            )
            response_with_context = custom_llm(prompt_context_formatted, self.api_key)
            answer_with_context = extract_text_from_response(response_with_context).strip()

            # Track this LLM call
            llm_call_history.append(create_llm_history_entry(
                "final_answer_without_subquestions",
                response_with_context,
                prompt=prompt_context_formatted
            ))

            return {
                "answer_with_subquestions": answer_with_subq,
                "answer_without_subquestions": answer_with_context,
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

        global llm_counter, context_length_total, llm_call_history

        # STEP 1: Retrieve documents for the original query first
        print(f"\n[STEP 1] Retrieving initial context for original query...")
        initial_retrieval = self.find_top_k_sentences(question, k=10)
        initial_context = [sent for _, sent in initial_retrieval]

        print(f"  → Retrieved {len(initial_context)} initial documents")

        # Format context for decomposition
        initial_context_summary = "\n".join([f"- {ctx}" for ctx in initial_context[:5]])  # Use top 5 for summary

        # STEP 2: Decompose the question with awareness of available context
        print(f"\n[STEP 2] Decomposing question with context awareness...")
        llm_counter += 1  # Count decomposition call

        # Call decompose with context awareness
        # sub_questions = decompose_question(question, self.api_key)
        sub_questions = [question]

        # Track initial decomposition
        llm_call_history.append({
            "type": "initial_decomposition",
            "question": question,
            "sub_questions": sub_questions,
            "initial_context_retrieved": len(initial_context),
            "initial_context_preview": initial_context[:3]  # Store preview
        })

        print(f"  → Generated {len(sub_questions)} sub-questions")

        sub_results = []
        previous_answers = {}
        previous_context_summary = None
        replan_events = []  # Track replanning events
        replan_counter = 0  # Track number of replans executed

        # Store initial context for potential use
        initial_context_dict = {
            "full": initial_context,
            "summary": initial_context_summary
        }

        # Process each sub-question sequentially using while loop for replan control
        i = 0
        while i < len(sub_questions):
            sub_q = sub_questions[i]
            try:
                modified_sub_q = sub_q
                
                # Check if sub-question contains references to previous answers
                for prev_q, prev_ans in previous_answers.items():
                    if any(ref in sub_q.lower() for ref in ["this", "that", "the", "these", "those", "it", "they", "he", "she","his","her","its","their"]):
                        # Ask LLM if this question refers to previous answers
                        check_prompt = f"""Previous question: {prev_q}
                        Previous answer: {prev_ans}
                        Current question: {sub_q}
                        Does the current question refer to the answer of the previous question? Answer yes or no."""

                        response = custom_llm(check_prompt, self.api_key)
                        should_replace = extract_text_from_response(response).strip().lower()

                        llm_counter += 1
                        llm_call_history.append(create_llm_history_entry(
                            "pronoun_check",
                            response,
                            sub_question=sub_q,
                            prompt=check_prompt
                        ))

                        if should_replace == "yes":
                            # Rewrite question to be self-contained
                            rewrite_prompt = f"""Rewrite the following question to be self-contained by replacing pronouns or references with the actual entities they refer to.
                            Previous question: {prev_q}
                            Previous answer: {prev_ans}
                            Current question: {sub_q}
                            Rewritten question:"""

                            response = custom_llm(rewrite_prompt, self.api_key)
                            modified_sub_q = extract_text_from_response(response).strip()
                            llm_counter += 1

                            llm_call_history.append(create_llm_history_entry(
                                "pronoun_rewrite",
                                response,
                                original=sub_q,
                                prompt=rewrite_prompt
                            ))
                            break
                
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

                # Check if replanning is needed after context extension
                accumulated_context = []
                for prev_result in sub_results:
                    accumulated_context.extend(prev_result['context'])
                accumulated_context.extend(context + prev_ans_context)

                replan_decision = self.check_replan_needed(
                    original_question=question,
                    current_sub_question=sub_q,
                    all_sub_questions=sub_questions,
                    accumulated_context=accumulated_context,
                    previous_answers=previous_answers
                )

                # Handle replanning if needed
                if replan_decision['needs_replan']:
                    # Check if we haven't exceeded max_replan limit
                    if replan_counter >= self.max_replan:
                        print(f"⚠ Replan requested but max_replan limit ({self.max_replan}) reached. Continuing without replan.")
                    else:
                        print(f"Replanning triggered at sub-question {i+1}: {replan_decision['reason']} (replan {replan_counter + 1}/{self.max_replan})")

                        # Prepare context summary for replanning
                        context_summary = "\n".join([
                            f"Sub-question: {r['sub_question']}\nAnswer: {r['answer']}"
                            for r in sub_results
                        ])

                        # Record replanning event
                        replan_event = {
                            'triggered_at_index': i,
                            'triggered_at_subq': sub_q,
                            'scope': replan_decision['replan_scope'],
                            'reason': replan_decision['reason'],
                            'old_sub_questions': sub_questions.copy(),
                            'replan_number': replan_counter + 1
                        }

                        if replan_decision['replan_scope'] == 'full':
                            # Full replan: Clear previous results and start fresh with new decomposition
                            print("Performing full replan from start...")
                            new_sub_questions = self.replan_subquestions(
                                original_question=question,
                                context_so_far=context_summary,
                                previous_answers=previous_answers,
                                replan_scope='full',
                                accumulated_context=accumulated_context
                            )

                            # Reset and start with new sub-questions from beginning
                            sub_questions = new_sub_questions
                            replan_event['new_sub_questions'] = new_sub_questions
                            print(f"New sub-questions after full replan: {new_sub_questions}")

                            # Clear previous results since we're starting fresh
                            sub_results = []
                            previous_answers = {}
                            previous_context_summary = None

                            replan_events.append(replan_event)
                            replan_counter += 1  # Increment replan counter

                            # Restart loop from index 0
                            i = 0
                            continue

                        elif replan_decision['replan_scope'] == 'partial':
                            # Partial replan: Keep previous answers, re-decompose remaining questions
                            print("Performing partial replan from current sub-question...")
                            remaining_sub_questions = self.replan_subquestions(
                                original_question=question,
                                context_so_far=context_summary,
                                previous_answers=previous_answers,
                                replan_scope='partial',
                                accumulated_context=accumulated_context
                            )

                            # Replace remaining sub-questions with new ones
                            sub_questions = sub_questions[:i] + remaining_sub_questions
                            replan_event['new_sub_questions'] = sub_questions
                            print(f"New remaining sub-questions after partial replan: {remaining_sub_questions}")

                            replan_events.append(replan_event)
                            replan_counter += 1  # Increment replan counter

                            # Continue from current index with new remaining questions
                            continue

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
                previous_answers[sub_q] = answer
                
                # Update context summary for next sub-question
                if not previous_context_summary:
                    previous_context_summary = f"For the question '{sub_q}', the answer is: {answer}"
                else:
                    previous_context_summary += f" For the question '{sub_q}', the answer is: {answer}"
                
            except Exception as e:
                print(f"Error processing sub-question: {str(e)}")
                sub_results.append({
                    "sub_question": sub_q,
                    "modified_sub_question": sub_q,
                    "context": [],
                    "answer": "Unable to process this sub-question due to error"
                })

            # Move to next sub-question
            i += 1

        # Generate final answers to the original question
        final_answers = self.answer_original_question(question, sub_results)

        return {
            "original_question": question,
            "sub_questions": sub_questions,
            "sub_results": sub_results,
            "final_answer_with_subquestions": final_answers["answer_with_subquestions"],
            "final_answer_without_subquestions": final_answers["answer_without_subquestions"],
            "replan_events": replan_events,  # Include replanning events for analysis
            "total_replans_executed": replan_counter,  # Total replans executed
            "max_replan_reached": replan_counter >= self.max_replan  # Whether max was reached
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
            global llm_call_history

            formatted_prompt = prompt.format(
                question=question,
                context="\n".join(context_sentences)
            )

            response = custom_llm(formatted_prompt, self.api_key)
            response_text = extract_text_from_response(response).strip().lower()

            # Track this LLM call
            llm_call_history.append(create_llm_history_entry(
                "can_answer_check",
                response,
                question=question,
                prompt=formatted_prompt
            ))

            return "yes" in response_text

        except Exception as e:
            print(f"Error checking if question can be answered: {str(e)}")
            return False

    def check_replan_needed(self, original_question: str, current_sub_question: str,
                          all_sub_questions: List[str], accumulated_context: List[str],
                          previous_answers: Dict[str, str]) -> Dict[str, Any]:
        """
        Check if replanning is needed based on current context and progress.

        Args:
            original_question: The original main question
            current_sub_question: Current sub-question being processed
            all_sub_questions: All decomposed sub-questions
            accumulated_context: All context gathered so far
            previous_answers: Dictionary of previous sub-questions and their answers

        Returns:
            Dictionary with 'needs_replan' (bool), 'replan_scope' (str: 'full' or 'partial')
        """
        prompt = """Given the original question, the current decomposed sub-questions, accumulated context, and progress so far, determine if replanning (re-decomposing the question) is needed.

Original Question: {original_question}

All Sub-questions:
{sub_questions}

Current Sub-question: {current_sub_question}

Previous Answers:
{previous_answers}

Accumulated Context:
{context}

Based on the context retrieved so far and the answers to previous sub-questions, does the current decomposition need to be revised? Consider:
1. Is the current decomposition still logical given what we've learned?
2. Are there missing intermediate steps that should be added?
3. Are some sub-questions now irrelevant or redundant?
4. Does the context suggest a different approach to answering the original question?

If replanning is needed, should we:
- 'full': Replan from the start (re-decompose all remaining questions including completed ones)
- 'partial': Replan from the current sub-question onwards (keep previous answers, re-decompose remaining questions)
- 'none': No replanning needed, continue with current plan

Respond in the following format only:
REPLAN: [yes/no]
SCOPE: [full/partial/none]
REASON: [brief explanation]"""

        try:
            global llm_counter, llm_call_history
            llm_counter += 1

            # Prepare previous answers text
            prev_answers_text = "\n".join([
                f"Q: {q}\nA: {a}" for q, a in previous_answers.items()
            ]) if previous_answers else "None yet"

            # Prepare sub-questions text
            sub_q_text = "\n".join([f"{i+1}. {q}" for i, q in enumerate(all_sub_questions)])

            formatted_prompt = prompt.format(
                original_question=original_question,
                sub_questions=sub_q_text,
                current_sub_question=current_sub_question,
                previous_answers=prev_answers_text,
                context="\n".join(accumulated_context[:20])  # Limit context to avoid token overflow
            )

            response = custom_llm(formatted_prompt, self.api_key)
            response_text = extract_text_from_response(response).strip()

            # Parse response
            needs_replan = False
            replan_scope = 'none'
            reason = ""

            lines = response_text.split('\n')
            for line in lines:
                if line.startswith('REPLAN:'):
                    needs_replan = 'yes' in line.lower()
                elif line.startswith('SCOPE:'):
                    if 'full' in line.lower():
                        replan_scope = 'full'
                    elif 'partial' in line.lower():
                        replan_scope = 'partial'
                    else:
                        replan_scope = 'none'
                elif line.startswith('REASON:'):
                    reason = line.replace('REASON:', '').strip()

            # Track this LLM call
            llm_call_history.append(create_llm_history_entry(
                "check_replan_needed",
                response,
                current_sub_question=current_sub_question,
                prompt=formatted_prompt,
                parsed_decision={
                    "needs_replan": needs_replan,
                    "replan_scope": replan_scope,
                    "reason": reason
                }
            ))

            return {
                'needs_replan': needs_replan,
                'replan_scope': replan_scope,
                'reason': reason
            }

        except Exception as e:
            print(f"Error checking replan need: {str(e)}")
            return {
                'needs_replan': False,
                'replan_scope': 'none',
                'reason': 'Error in replanning check'
            }

    def replan_subquestions(self, original_question: str, context_so_far: str,
                          previous_answers: Dict[str, str], replan_scope: str,
                          accumulated_context: List[str] = None) -> List[str]:
        """
        Re-decompose the question based on current context and progress.

        Args:
            original_question: The original main question
            context_so_far: Summary of context and answers gathered so far
            previous_answers: Dictionary of previous sub-questions and their answers
            replan_scope: 'full' for complete re-decomposition, 'partial' for remaining questions only
            accumulated_context: Full accumulated context sentences retrieved so far

        Returns:
            List of new sub-questions
        """
        # Format accumulated context for the prompt
        context_text = ""
        if accumulated_context:
            # Limit to avoid token overflow, use most recent/relevant context
            limited_context = accumulated_context[-50:] if len(accumulated_context) > 50 else accumulated_context
            context_text = "\n\nFull Retrieved Context:\n" + "\n".join([f"- {ctx}" for ctx in limited_context])

        if replan_scope == 'full':
            prompt = """You are replanning the question decomposition based on what we've learned so far.

Original Question: {original_question}

What we've learned so far:
{context_so_far}
{accumulated_context}

CRITICAL INSTRUCTIONS:
1. Use the retrieved context above to understand what information IS available
2. AVOID repeating failed search directions or asking questions that cannot be answered with the available context
3. Design sub-questions that can be answered with the information we have access to

Decomposition Guidelines:
- Only break down if the question requires finding and connecting multiple distinct pieces of information
- Each sub-question should target a specific, essential piece of information
- Avoid generating redundant or overlapping sub-questions
- Keep total number of sub-questions minimal (usually 2-4)

Logical Progression Types:
- **Parallel**: Independent sub-questions that both contribute to the answer
- **Sequential**: Sub-questions that build upon each other step-by-step
- **Comparative**: Questions that compare attributes between items

For comparison questions (A vs B):
- First identify the specific attribute being compared for each item
- Ask about that attribute for each item separately
- For complex comparisons, add a final question to compare findings

Output format: Provide a fresh decomposition as a list of sub-questions, one per line.
Each sub-question must be necessary, distinct, and answerable with available context."""
        else:  # partial
            prompt = """You are replanning to decompose the REMAINING parts of the question based on what we've learned.

Original Question: {original_question}

What we've already answered:
{previous_answers}

Additional context:
{context_so_far}
{accumulated_context}

CRITICAL INSTRUCTIONS:
1. Use the retrieved context above to understand what information IS available
2. AVOID repeating failed search directions or asking questions that cannot be answered with the available context
3. Design sub-questions that can be answered with the information we have access to
4. Build upon what we've already answered - don't ask redundant questions

Decomposition Guidelines:
- Only break down if the question requires finding and connecting multiple distinct pieces of information
- Each sub-question should target a specific, essential piece of information
- Avoid generating redundant or overlapping sub-questions
- Keep total number of sub-questions minimal (usually 2-4)

Logical Progression Types:
- **Parallel**: Independent sub-questions that both contribute to the answer
- **Sequential**: Sub-questions that build upon each other step-by-step
- **Comparative**: Questions that compare attributes between items

For comparison questions (A vs B):
- First identify the specific attribute being compared for each item
- Ask about that attribute for each item separately
- For complex comparisons, add a final question to compare findings

Output format: Provide sub-questions for the REMAINING parts that still need to be answered, one per line.
Each sub-question must be necessary, distinct, and answerable with available context."""

        try:
            global llm_counter, llm_call_history
            llm_counter += 1

            prev_answers_text = "\n".join([
                f"Q: {q}\nA: {a}" for q, a in previous_answers.items()
            ]) if previous_answers else "None yet"

            formatted_prompt = prompt.format(
                original_question=original_question,
                context_so_far=context_so_far,
                previous_answers=prev_answers_text,
                accumulated_context=context_text
            )

            response = custom_llm(formatted_prompt, self.api_key)
            response_text = extract_text_from_response(response).strip()

            # Track this LLM call
            llm_call_history.append(create_llm_history_entry(
                "replan_decomposition",
                response,
                scope=replan_scope,
                prompt=formatted_prompt
            ))

            # Parse sub-questions from response
            new_sub_questions = []
            for line in response_text.split('\n'):
                line = line.strip()
                # Remove numbering if present
                if line and not line.startswith('#'):
                    # Remove common prefixes like "1.", "Q1:", etc.
                    import re
                    cleaned = re.sub(r'^\d+[\.\)]\s*', '', line)
                    cleaned = re.sub(r'^Q\d+:\s*', '', cleaned)
                    if cleaned:
                        new_sub_questions.append(cleaned)

            return new_sub_questions if new_sub_questions else [original_question]

        except Exception as e:
            print(f"Error replanning sub-questions: {str(e)}")
            # Return the original question as fallback
            return [original_question]


def chain_rag(dataset_name: str, use_cache: bool = True, use_sentence_rewriting: bool = True, num_samples: int = None, max_replan: int = 3):
    """
    Execute ChainRAG algorithm

    Args:
        dataset_name: Dataset name
        use_cache: Whether to use cache
        use_sentence_rewriting: Whether to rewrite sentences for independence
        num_samples: Number of samples to process (None for all)
        max_replan: Maximum number of replanning attempts allowed (default: 3)
    """
    global llm_counter, API_KEY, total_questions, context_length_total, processing_time_total, llm_call_history

    # Setup output directories with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("processed_data") / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"results_{timestamp}.jsonl"

    # Initialize planner and load dataset
    planner = QuestionPlanner(API_KEY, dataset_name, use_cache, use_sentence_rewriting, max_replan)
    print(f"Output will be saved to: {output_file}")
    data = load_dataset(dataset_name)

    # Limit to num_samples if specified
    if num_samples is not None:
        data = data[:num_samples]
        print(f"Processing {num_samples} samples from {dataset_name}")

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

        # Reset counter and LLM history for this question
        question_llm_counter = 0
        question_context_length = 0
        llm_call_history = []  # Reset LLM call history for this question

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
                "processing_time": question_processing_time,
                "replan_events": result.get("replan_events", []),
                "num_replans": len(result.get("replan_events", [])),
                "total_replans_executed": result.get("total_replans_executed", 0),
                "max_replan_reached": result.get("max_replan_reached", False),
                "llm_call_history": llm_call_history  # Save all LLM prompts and responses
            }
            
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

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Run ChainRAG algorithm on specified dataset")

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
        "--no_sentence_rewriting",
        action="store_true",
        help="Disable sentence rewriting for independence. When disabled, sentences may contain pronouns and references that require context from other sentences. (default: rewriting enabled)"
    )

    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of samples to process from the dataset (default: process all samples)"
    )

    parser.add_argument(
        "--max_replan",
        type=int,
        default=3,
        help="Maximum number of replanning attempts allowed (default: 3)"
    )

    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    chain_rag(
        dataset_name=args.dataset,
        use_cache=not args.no_cache,
        use_sentence_rewriting=not args.no_sentence_rewriting,
        num_samples=args.num_samples,
        max_replan=args.max_replan
    )