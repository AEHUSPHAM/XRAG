import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from FlagEmbedding import BGEM3FlagModel
from llm_provider import get_llm_provider
import warnings

warnings.filterwarnings("ignore")

print("Loading models...")

# Device setup
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# LLM for question decomposition and answering
# You can switch between providers: "qwen" or "gemini"
# llm = get_llm_provider(
#     provider_type="qwen",
#     model_name="Qwen/Qwen3-30B-A3B-Thinking-2507"
# )
llm = get_llm_provider(
    provider_type="gemini",
    model_name="gemini-2.5-flash-lite"
)
# Embedding model for retrieval (BGE-M3)
embedding_model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)

# For GCT metrics - NLI Model for entailment
nli_model_name = 'MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli'
nli_tokenizer = AutoTokenizer.from_pretrained(nli_model_name)
nli_model = AutoModelForSequenceClassification.from_pretrained(nli_model_name).to(device)

print("Models loaded successfully.\n")

# Placebo document for faithfulness calculation
PLACEBO_DOC = "This is a generic placeholder document with no specific information about the query. It contains general text that should not provide meaningful answers to specific questions."


class SimpleRAG:
    def __init__(self, documents, max_tokens=2000, top_k=3,
                 decompose_temp=0.7, answer_temp=0.3, auto_index=True):
        """
        Initialize RAG system with a document store.

        Args:
            documents: list of dicts with 'id' and 'text' keys
            max_tokens: maximum tokens for LLM generation (default: 2000)
            top_k: number of documents to retrieve (default: 3)
            decompose_temp: temperature for question decomposition (default: 0.7)
            answer_temp: temperature for answer generation (default: 0.3)
            auto_index: whether to automatically index documents on init (default: True)
        """
        # Validate documents
        if not documents:
            raise ValueError("Documents list cannot be empty")
        for i, doc in enumerate(documents):
            if not isinstance(doc, dict):
                raise ValueError(f"Document at index {i} is not a dictionary")
            if 'id' not in doc or 'text' not in doc:
                raise ValueError(f"Document at index {i} missing 'id' or 'text' key")

        self.documents = documents
        self.doc_embeddings = None
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.decompose_temp = decompose_temp
        self.answer_temp = answer_temp
        self.llm = llm  # Store reference to global LLM
        if auto_index:
            self._index_documents()

    def _index_documents(self):
        """Create embeddings for all documents."""
        print("Indexing documents...")
        doc_texts = [doc['text'] for doc in self.documents]

        # BGE-M3 returns dict with 'dense_vecs'
        embeddings_output = embedding_model.encode(doc_texts, return_dense=True, return_sparse=False, return_colbert_vecs=False)
        self.doc_embeddings = np.array(embeddings_output['dense_vecs'])

        print(f"Indexed {len(self.documents)} documents.\n")

    def retrieve(self, query, top_k=None):
        """Retrieve top-k most relevant documents for a query."""
        if top_k is None:
            top_k = self.top_k
        # Encode query with BGE-M3
        query_output = embedding_model.encode([query], return_dense=True, return_sparse=False, return_colbert_vecs=False)
        query_embedding = np.array(query_output['dense_vecs'])

        # Compute cosine similarity
        similarities = np.dot(query_embedding, self.doc_embeddings.T)[0]
        norms = np.linalg.norm(query_embedding) * np.linalg.norm(self.doc_embeddings, axis=1)
        similarities = similarities / (norms + 1e-8)

        # Get top-k document indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        retrieved_docs = []
        for idx in top_indices:
            retrieved_docs.append({
                'id': self.documents[idx]['id'],
                'text': self.documents[idx]['text'],
                'score': float(similarities[idx])
            })

        return retrieved_docs

    def decompose_question(self, question):
        """Decompose a multi-hop question into sub-questions using LLM with dependency placeholders."""
        prompt = f"""You are a helpful AI assistant that breaks down complex questions into minimal necessary sub-questions.

Question: {question}

Guidelines:
1. Only break down if the question requires finding and connecting multiple distinct pieces of information
2. Each sub-question should target a specific, essential piece of information
3. Avoid generating redundant or overlapping sub-questions
4. Keep the total number of sub-questions minimal (usually 2-4 at most)

**IMPORTANT - Dependency Tracking:**
- Use descriptive placeholders in BRACKETS [description of entity] to mark dependencies between sub-questions
- Placeholders should describe WHAT the entity is, not just a name
- Examples: [the conquered region], [the Python creator], [the company founder], [the birth year]
- If a sub-question is INDEPENDENT (doesn't need previous answers), use NO placeholders
- If a sub-question DEPENDS on a previous answer, use a descriptive bracketed placeholder
- Make placeholders SHORT and DESCRIPTIVE (2-5 words max)
- Always use this format: [descriptive phrase about the entity]

**Logical Progression Types**:

- **Sequential (with dependencies)**: Later questions depend on earlier answers
  Example: "Who was ordered to force a Tibetan assault into the region conquered by Yellow Tiger?"
  → ["Which region did Yellow Tiger conquer?", "Who was ordered to force a Tibetan assault into [the conquered region]?"]

  Example: "Where did the creator of Python work after leaving Google?"
  → ["Who created Python?", "Where did [the Python creator] work after leaving Google?"]

- **Parallel (independent)**: Questions don't depend on each other
  Example: "What are the causes and consequences of climate change?"
  → ["What are the main causes of climate change?", "What are the consequences of climate change?"]

- **Comparative**: Questions that compare attributes between items
  Example: "Which film has the director born earlier, Film A or Film B?"
  → ["Who directed Film A and when was this director born?", "Who directed Film B and when was this director born?"]

**Examples:**
- Independent: ["What is X?", "What is Y?"] - No placeholders, parallel execution
- Dependent: ["What is X?", "What happened to [entity X] in 2020?"] - [entity X] = answer to first question
- Mixed: ["Who founded company X?", "When was company X founded?", "What did [the company founder] do after founding [the company]?"]

Output format: JSON array of sub-questions with descriptive bracketed placeholders for dependencies
Example: ["Who created Python?", "Where did [the Python creator] work after Google?"]

Break down this question into minimal necessary sub-questions:"""

        response = self.llm.generate(prompt, max_tokens=self.max_tokens, temperature=self.decompose_temp)

        # Handle None or empty response
        if not response:
            print("Warning: Empty response from LLM, using original question")
            return [question]

        # Try to parse JSON response first
        try:
            import re
            import json

            cleaned_response = response.strip()

            # Extract JSON part if wrapped in markdown
            if '```json' in cleaned_response:
                cleaned_response = cleaned_response.split('```json')[1].split('```')[0]
            elif '```' in cleaned_response:
                cleaned_response = cleaned_response.split('```')[1].split('```')[0]

            cleaned_response = cleaned_response.strip()

            # Try to parse as JSON array
            try:
                subquestions = json.loads(cleaned_response)
                if isinstance(subquestions, list) and subquestions:
                    return subquestions
            except json.JSONDecodeError:
                # If JSON parsing fails, try manual list parsing
                if cleaned_response.startswith('[') and cleaned_response.endswith(']'):
                    items = cleaned_response[1:-1].split('","')
                    subquestions = [item.strip('"\'') for item in items if item.strip()]
                    if subquestions:
                        return subquestions

        except Exception as e:
            print(f"JSON parsing failed: {e}, falling back to line parsing")

        # Fallback: Extract sub-questions from numbered lines
        lines = response.split('\n')
        subquestions = []
        for line in lines:
            line = line.strip()
            if line and any(line.startswith(f"{i}.") for i in range(1, 10)):
                # Remove numbering
                subq = line.split('.', 1)[1].strip() if '.' in line else line
                subquestions.append(subq)

        return subquestions if subquestions else [question]

    def generate_answer(self, query, context_docs):
        """Generate an answer based on query and retrieved documents using LLM."""
        # Combine retrieved documents into context
        context = "\n\n".join([f"Document {i+1}: {doc['text']}" for i, doc in enumerate(context_docs)])

        prompt = f"""Answer the question based on the context below. The answer should be a statement that can answer the question with the information from the context.

Context:
{context}

Question: {query}

Answer:"""

        response = self.llm.generate(prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

        # Handle None or empty response
        if not response:
            print("Warning: Empty response from LLM for answer generation")
            return "Unable to generate answer"

        # Extract just the answer part
        if "Answer:" in response:
            answer = response.split("Answer:")[-1].strip()
        else:
            answer = response.strip()

        return answer if answer else "Unable to generate answer"

    def generate_structured_answer(self, query, context_docs, previous_answers=None):
        """
        Generate a structured answer with potential sub-query decomposition.

        Args:
            query: The sub-question to answer
            context_docs: List of retrieved documents
            previous_answers: List of previous Q&A pairs for context

        Returns:
            dict with keys:
                - answer: The answer text
                - cited_from: ID of the document used
                - sub_queries: List of new sub-queries if further decomposition needed
                - has_info: Boolean indicating if enough information was found
                - reasoning: Thinking process
        """
        # Combine retrieved documents into context with IDs
        context = "\n\n".join([f"Document {doc['id']}: {doc['text']}" for doc in context_docs])

        # Add previous answers if available
        previous_context = ""
        if previous_answers:
            previous_context = "\n\nPrevious answers:\n" + "\n".join([
                f"Q: {qa['query']}\nA: {qa['answer']}" for qa in previous_answers
            ])

        prompt = f"""Answer the question based on the context below. The answer should cite information from EXACTLY ONE document only.

IMPORTANT CONSTRAINTS:
1. You must return an answer that cites from 1 document only
2. If the question cannot be answered from a single document, return "Not enough information"
3. ONLY use "sub_queries" field if the current question is too complex and must be broken down (leave it empty otherwise)

Context:
{context}{previous_context}

Current sub-query: {query}

TASK:
Answer the sub-query using the given context. Provide your reasoning for how you found the answer.

**When to provide sub_queries:**
- ONLY if the current question is inherently too complex to answer from one document
- For example: "What award did X receive and what year?" requires two pieces of info
- Leave sub_queries EMPTY if you can answer the question (even partially) or if there's not enough info

Return your response in this JSON format:
{{
    "answer": "your answer here or 'Not enough information'",
    "reasoning": "your thinking process: what you looked for, why you chose this document, how you arrived at the answer",
    "cited_from": "document_id that was used (or null if no info)",
    "sub_queries": [],  // ONLY fill this if question is too complex, otherwise leave empty
    "has_info": true or false
}}

Response:"""

        response = self.llm.generate(prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

        # Handle None or empty response
        if not response:
            print("Warning: Empty response from LLM for structured answer generation")
            return {
                "answer": "Unable to generate answer",
                "cited_from": None,
                "sub_queries": [],
                "has_info": False
            }

        # Try to parse JSON response
        try:
            # Extract JSON from response (handle cases where LLM adds text around JSON)
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
            else:
                # Fallback to simple parsing
                result = {
                    "answer": response.strip(),
                    "cited_from": context_docs[0]['id'] if context_docs else None,
                    "sub_queries": [],
                    "has_info": "not enough information" not in response.lower(),
                    "new_simplified_query": None
                }

            # Validate result has required keys
            required_keys = ["answer", "reasoning", "cited_from", "sub_queries", "has_info"]
            for key in required_keys:
                if key not in result:
                    if key == "sub_queries":
                        result[key] = []
                    elif key == "has_info":
                        result[key] = False
                    elif key == "reasoning":
                        result[key] = "No reasoning provided"
                    else:
                        result[key] = None

            return result

        except json.JSONDecodeError as e:
            print(f"Warning: Failed to parse JSON response: {e}")
            print(f"Response was: {response}")
            # Fallback response
            return {
                "answer": response.strip(),
                "reasoning": "Failed to parse - no reasoning available",
                "cited_from": context_docs[0]['id'] if context_docs else None,
                "sub_queries": [],
                "has_info": "not enough information" not in response.lower()
            }

    def multi_hop_qa(self, question, max_hops=3):
        """
        Perform multi-hop question answering with question decomposition.

        Returns:
            - final_answer: The answer to the original question
            - hops: List of intermediate reasoning steps
        """
        print(f"Question: {question}\n")

        # Step 1: Decompose the question into sub-questions
        print("--- DECOMPOSING QUESTION ---")
        subquestions = self.decompose_question(question)
        print(f"Decomposed into {len(subquestions)} sub-questions:")
        for i, subq in enumerate(subquestions, 1):
            print(f"  {i}. {subq}")
        print()

        # Step 2: Answer each sub-question sequentially
        hops = []
        accumulated_context = ""

        for hop_num, subquestion in enumerate(subquestions, 1):
            print(f"--- HOP {hop_num} ---")

            # Include previous answers as context for subsequent questions
            if accumulated_context:
                query_with_context = f"{subquestion}\n\nPrevious context: {accumulated_context}"
            else:
                query_with_context = subquestion

            print(f"Sub-question: {subquestion}")

            # Retrieve relevant documents
            retrieved_docs = self.retrieve(query_with_context, top_k=3)
            print(f"Retrieved {len(retrieved_docs)} documents")

            # Generate answer
            answer = self.generate_answer(query_with_context, retrieved_docs)
            print(f"Answer: {answer}\n")

            hops.append({
                'hop': hop_num,
                'subquestion': subquestion,
                'query': query_with_context,
                'query_for_relevance': subquestion,  # Original subquestion for relevance calculation
                'retrieved_docs': retrieved_docs,
                'answer': answer
            })

            # Accumulate context for next hop
            accumulated_context += f" {answer}"

        # Step 3: Generate final answer based on all hops
        print("--- GENERATING FINAL ANSWER ---")
        final_context = "\n".join([f"Q{h['hop']}: {h['subquestion']}\nA{h['hop']}: {h['answer']}" for h in hops])

        final_prompt = f"""Based on the following step-by-step reasoning. The answer should be a statement that can answer the question with the information from the context.

Original Question: {question}

Reasoning:
{final_context}

Final Answer:"""

        response = self.llm.generate(final_prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

        # Handle None or empty response
        if not response:
            print("Warning: Empty response from LLM for final answer")
            final_answer = hops[-1]['answer'] if hops else "Unable to answer"
        else:
            # Extract final answer
            if "Final Answer:" in response:
                final_answer = response.split("Final Answer:")[-1].strip()
            else:
                final_answer = response.strip() if response.strip() else (hops[-1]['answer'] if hops else "Unable to answer")

        print(f"Final Answer: {final_answer}\n")

        return final_answer, hops

    def adaptive_multi_hop_qa(self, question, max_iterations=10, initial_top_k=4):
        """
        Perform adaptive multi-hop question answering with dynamic query decomposition.

        This method implements a queue-based approach where:
        1. Questions are decomposed into sub-queries
        2. Each sub-query is answered using a single document
        3. If a sub-query needs multiple documents, it's further decomposed
        4. If information is insufficient, re-planning occurs

        Args:
            question: The main question to answer
            max_iterations: Maximum number of iterations to prevent infinite loops
            initial_top_k: Number of sub-questions for initial decomposition

        Returns:
            - final_answer: The answer to the original question
            - answers: List of all intermediate answers with citations
        """
        print(f"Question: {question}\n")

        # Step 1: Initial decomposition
        print("--- INITIAL DECOMPOSITION ---")
        sub_queries = self.decompose_question(question)

        # Limit initial sub-queries
        if len(sub_queries) > initial_top_k:
            sub_queries = sub_queries[:initial_top_k]

        print(f"Decomposed into {len(sub_queries)} sub-questions:")
        for i, subq in enumerate(sub_queries, 1):
            print(f"  {i}. {subq}")
        print()

        # Step 2: Process sub-queries adaptively
        answers = []
        iteration = 0
        query_queue = list(sub_queries)  # Queue of queries to process
        reasoning_context = ""

        while iteration < max_iterations and len(query_queue) > 0:
            iteration += 1

            # Get next query from queue
            current_query = query_queue.pop(0)

            print(f"--- ITERATION {iteration} ---")
            print(f"Processing: {current_query}")
            print(f"Remaining in queue: {len(query_queue)}")

            # Retrieve relevant documents
            retrieved_docs = self.retrieve(current_query, top_k=3)
            print(f"Retrieved {len(retrieved_docs)} documents")

            # Generate structured answer
            result = self.generate_structured_answer(
                current_query,
                retrieved_docs,
                previous_answers=answers
            )

            print(f"Answer: {result['answer']}")
            print(f"Cited from: {result['cited_from']}")
            print(f"Has info: {result['has_info']}")

            # Check if we need to handle insufficient information
            if not result['has_info'] or "not enough information" in result['answer'].lower():
                print(f"⚠ Insufficient information for: {current_query}")

                # Re-plan: decompose remaining queries with context of failure
                if len(query_queue) > 0 or len(answers) > 0:
                    print("Re-planning remaining queries...")
                    answers_text = "\n".join([f"Q: {a['query']}\nA: {a['answer']}" for a in answers])
                    reasoning_context = f"""Previous attempt failed to answer: "{current_query}"

Completed answers so far:
{answers_text}

Original question: {question}

Please provide alternative sub-questions to answer the original question, avoiding the failed query approach."""

                    # Get new plan
                    replan_prompt = f"""{reasoning_context}

Decompose into upto 3 new sub-questions that can help answer the original question. Output only the sub-questions, one per line, numbered.

Sub-questions:"""

                    replan_response = self.llm.generate(replan_prompt, max_tokens=self.max_tokens, temperature=self.decompose_temp)

                    # Parse new sub-questions
                    new_queries = []
                    if replan_response:
                        lines = replan_response.split('\n')
                        for line in lines:
                            line = line.strip()
                            if line and any(line.startswith(f"{i}.") for i in range(1, 10)):
                                subq = line.split('.', 1)[1].strip() if '.' in line else line
                                new_queries.append(subq)

                    if new_queries:
                        print(f"Added {len(new_queries)} new queries from re-planning")
                        query_queue = new_queries + query_queue
                else:
                    print("No more queries to process and no previous answers. Stopping.")
                    break

            else:
                # Successfully answered - store it
                answers.append({
                    'iteration': iteration,
                    'query': current_query,
                    'answer': result['answer'],
                    'cited_from': result['cited_from'],
                    'retrieved_docs': retrieved_docs
                })

                # Check if LLM wants to further decompose this query
                if result['sub_queries'] and len(result['sub_queries']) > 0:
                    print(f"LLM suggested {len(result['sub_queries'])} sub-queries for further decomposition")
                    for sq in result['sub_queries']:
                        print(f"  - {sq}")
                    # Insert new sub-queries at the front of the queue
                    query_queue = result['sub_queries'] + query_queue

            print()

        # Step 3: Generate final answer from all accumulated answers
        if not answers:
            print("--- NO ANSWERS GENERATED ---")
            return "Unable to answer the question with available information.", []

        print("--- GENERATING FINAL ANSWER ---")
        print(f"Processed {len(answers)} sub-queries successfully")

        final_context = "\n".join([
            f"Q{i+1}: {a['query']}\nA{i+1}: {a['answer']} (cited from: {a['cited_from']})"
            for i, a in enumerate(answers)
        ])

        final_prompt = f"""Based on the following step-by-step reasoning, provide a comprehensive final answer to the original question.

Original Question: {question}

Reasoning chain:
{final_context}

Provide a complete and concise final answer that synthesizes the information above:"""

        final_response = self.llm.generate(final_prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

        # Handle None or empty response
        if not final_response:
            print("Warning: Empty response from LLM for final answer")
            final_answer = answers[-1]['answer'] if answers else "Unable to answer"
        else:
            final_answer = final_response.strip()

        print(f"Final Answer: {final_answer}\n")

        return final_answer, answers

    def simple_adaptive_qa(self, question, max_replans=3):
        """
        Simple adaptive QA following user's original idea.

        Flow:
        1. Decompose question → sub_queries
        2. For each sub_query:
           - Retrieve docs
           - Get answer (1-doc citation only)
           - If "not enough info":
             * Retry retrieval once
             * Still failed? → Re-plan entire question
           - If LLM suggests sub-queries:
             * Replace current query with them
        3. Synthesize final answer

        Args:
            question: The question to answer
            max_replans: Maximum number of re-planning attempts

        Returns:
            final_answer, answers_list
        """
        print(f"Question: {question}\n")

        # Step 1: Initial decomposition
        print("--- DECOMPOSING QUESTION ---")
        sub_queries = self.decompose_question(question)
        print(f"Sub-queries: {sub_queries}\n")

        # Step 2: Process sub-queries
        answers = []
        index = 0
        replan_count = 0

        while index < len(sub_queries):
            sub_query = sub_queries[index]
            print(f"--- Processing [{index+1}/{len(sub_queries)}]: {sub_query} ---")

            # Retrieve documents
            retrieved_docs = self.retrieve(sub_query, top_k=3)
            print(f"Retrieved {len(retrieved_docs)} docs")

            # Generate structured answer (1-doc citation)
            result = self.generate_structured_answer(sub_query, retrieved_docs, answers)

            # Case 1: Not enough information
            if not result['has_info'] or "not enough information" in result['answer'].lower():
                print(f"⚠ Not enough info. Retrying retrieval...")

                # Retry retrieval ONCE with more docs
                retrieved_docs = self.retrieve(sub_query, top_k=5)
                result = self.generate_structured_answer(sub_query, retrieved_docs, answers)

                # Still not enough?
                if not result['has_info'] or "not enough information" in result['answer'].lower():
                    print(f"⚠ Still not enough info. Re-planning...")

                    if replan_count >= max_replans:
                        print(f"⚠ Max replans ({max_replans}) reached. Skipping this query.")
                        index += 1
                        continue

                    # Re-plan entire question
                    replan_count += 1
                    context = "\n".join([f"Q: {a['query']}\nA: {a['answer']}" for a in answers])
                    replan_prompt = f"""Failed to answer: "{sub_query}"

Completed so far:
{context}

Original question: {question}

Provide NEW sub-questions to answer the original question. Output only sub-questions, one per line, numbered.

Sub-questions:"""

                    replan_response = self.llm.generate(replan_prompt, max_tokens=self.max_tokens, temperature=self.decompose_temp)

                    # Parse new sub-queries
                    new_queries = []
                    if replan_response:
                        lines = replan_response.split('\n')
                        for line in lines:
                            line = line.strip()
                            if line and any(line.startswith(f"{i}.") for i in range(1, 10)):
                                subq = line.split('.', 1)[1].strip() if '.' in line else line
                                new_queries.append(subq)

                    if new_queries:
                        print(f"Re-planned into {len(new_queries)} new sub-queries")
                        sub_queries = new_queries
                        index = 0  # Start over
                    else:
                        print("Re-planning failed. Skipping.")
                        index += 1
                    continue

            # Case 2: LLM suggests further decomposition
            if result['sub_queries'] and len(result['sub_queries']) > 0:
                print(f"LLM suggests breaking into {len(result['sub_queries'])} sub-queries")
                # Replace current query with new sub-queries
                sub_queries = sub_queries[:index] + result['sub_queries'] + sub_queries[index+1:]
                print(f"Updated queue: {sub_queries}")
                # Don't increment index - process first new sub-query next
                continue

            # Case 3: Success - store answer and move on
            print(f"✓ Answer: {result['answer']}")
            print(f"  Cited from: {result['cited_from']}\n")

            answers.append({
                'query': sub_query,
                'answer': result['answer'],
                'cited_from': result['cited_from'],
                'retrieved_docs': retrieved_docs
            })

            index += 1

        # Step 3: Generate final answer
        if not answers:
            return "Unable to answer the question.", []

        print("--- GENERATING FINAL ANSWER ---")
        final_context = "\n".join([
            f"Q: {a['query']}\nA: {a['answer']} (from {a['cited_from']})"
            for a in answers
        ])

        final_prompt = f"""Based on the reasoning below, answer the original question.

Original question: {question}

Reasoning:
{final_context}

Final answer:"""

        final_answer = self.llm.generate(final_prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

        if not final_answer:
            final_answer = answers[-1]['answer']
        else:
            final_answer = final_answer.strip()

        print(f"Final Answer: {final_answer}\n")

        return final_answer, answers

    def calculate_gct_metrics(self, hops):
        """
        Calculate GCT (Grounded Causal Tracing) metrics for the reasoning chain.

        Returns:
            - gct_score: Final GCT score (geometric mean of link scores)
            - hop_metrics: Detailed metrics for each hop
        """
        print("\n--- CALCULATING GCT METRICS ---")

        link_scores = []
        hop_metrics = []

        for hop in hops:
            hop_num = hop['hop']
            # Use the query_for_relevance (original subquestion) for relevance calculation
            query = hop.get('query_for_relevance', hop['subquestion'])
            retrieved_docs = hop['retrieved_docs']
            answer = hop['answer']

            print(f"\n--- Evaluating Hop {hop_num} ---")

            # Combine retrieved documents
            combined_doc = "\n".join([doc['text'] for doc in retrieved_docs])

            # 1. Calculate P_rel (Relevance) using BGE-M3 colbert score
            # Compute score for each document separately
            p_rel_scores = []
            for doc in retrieved_docs:
                score = embedding_model.compute_score([[query, doc['text']]])
                p_rel_scores.append(score['colbert'][0])
            # Average colbert scores across retrieved documents
            p_rel = np.mean(p_rel_scores)
            print(f"P_rel (Relevance): {p_rel:.4f}")

            # 2. Calculate P_entail (Entailment) using NLI model
            nli_input = nli_tokenizer(combined_doc, answer, truncation=True, return_tensors="pt")
            nli_input = {k: v.to(device) for k, v in nli_input.items()}

            with torch.no_grad():
                nli_output = nli_model(**nli_input)
                prediction = torch.softmax(nli_output.logits[0], -1).tolist()

            # prediction is [entailment, neutral, contradiction]
            entailment_score = prediction[0]  # First element is entailment
            p_entail = entailment_score
            print(f"P_entail (Entailment): {p_entail:.4f} (neutral: {prediction[1]:.4f}, contradiction: {prediction[2]:.4f})")

            # 3. Calculate Faithfulness Impact via counterfactual
            # Generate answer with placebo document
            placebo_answer = self.generate_answer(query, [{'text': PLACEBO_DOC, 'id': 'placebo'}])

            # Use BGE-M3 dense embeddings for semantic similarity - batch encode for efficiency
            embeddings_output = embedding_model.encode([answer, placebo_answer], return_dense=True, return_sparse=False, return_colbert_vecs=False)
            embeddings_array = np.array(embeddings_output['dense_vecs'])

            original_vec = embeddings_array[0]
            placebo_vec = embeddings_array[1]

            # Cosine similarity
            similarity = np.dot(original_vec, placebo_vec) / (np.linalg.norm(original_vec) * np.linalg.norm(placebo_vec) + 1e-8)
            faithfulness_impact = 1 - similarity
            print(f"Faithfulness Impact: {faithfulness_impact:.4f}")

            # Calculate link score
            link_score = p_rel * p_entail * faithfulness_impact
            link_scores.append(link_score)
            print(f"--> GCT Link Score for Hop {hop_num}: {link_score:.4f}")

            hop_metrics.append({
                'hop': hop_num,
                'p_rel': float(p_rel),
                'p_entail': float(p_entail),
                'faithfulness_impact': float(faithfulness_impact),
                'link_score': float(link_score),
                'query_used': query  # Store the actual query used for retrieval
            })

        # Final GCT score: geometric mean of link scores
        if link_scores:
            gct_score = np.power(np.prod(link_scores), 1.0/len(link_scores))
        else:
            gct_score = 0.0

        print(f"\n--- FINAL GCT SCORE: {gct_score:.4f} ---\n")

        return gct_score, hop_metrics


def load_musique_data(json_path):
    """Load MuSiQue dataset and extract documents."""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file not found: {json_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format in {json_path}: {e}")

    # Extract all unique documents from the dataset
    doc_store = {}
    for example in data:
        if 'paragraphs' in example:
            for para in example['paragraphs']:
                doc_id = para.get('title', para.get('idx', str(len(doc_store))))
                doc_text = para.get('paragraph_text', '')
                if doc_id not in doc_store and doc_text:
                    doc_store[doc_id] = doc_text

    # Convert to list format
    documents = [{'id': doc_id, 'text': text} for doc_id, text in doc_store.items()]

    return documents, data


def evaluate_on_musique(examples, num_examples=10, per_sample_embedding=True,
                       max_tokens=2000, top_k=3, decompose_temp=0.7, answer_temp=0.3):
    """
    Evaluate RAG system on MuSiQue examples.

    Args:
        examples: List of MuSiQue examples with 'paragraphs', 'question', and 'answer' fields
        num_examples: Number of examples to evaluate
        per_sample_embedding: If True, create separate embeddings for each sample's documents.
                             If False, use a single global RAG system (requires rag_system arg).
        max_tokens: Maximum tokens for LLM generation
        top_k: Number of documents to retrieve
        decompose_temp: Temperature for question decomposition
        answer_temp: Temperature for answer generation

    Returns:
        List of evaluation results
    """
    results = []

    for i, example in enumerate(examples[:num_examples]):
        question = example.get('question', '')
        gold_answer = example.get('answer', '')

        print(f"\n{'='*80}")
        print(f"Example {i+1}/{num_examples}")
        print(f"{'='*80}")

        if per_sample_embedding:
            # Extract documents for this specific sample
            sample_documents = []
            if 'paragraphs' in example:
                for para in example['paragraphs']:
                    doc_id = para.get('title', para.get('idx', f'doc_{len(sample_documents)}'))
                    doc_text = para.get('paragraph_text', '')
                    if doc_text:
                        sample_documents.append({'id': doc_id, 'text': doc_text})

            if not sample_documents:
                print(f"Warning: No documents found for example {i+1}, skipping...")
                continue

            print(f"Creating RAG system with {len(sample_documents)} sample-specific documents...")
            # Create a new RAG instance for this sample
            rag_system = SimpleRAG(
                sample_documents,
                max_tokens=max_tokens,
                top_k=top_k,
                decompose_temp=decompose_temp,
                answer_temp=answer_temp
            )
        else:
            raise ValueError("Global RAG system not supported in this mode. Set per_sample_embedding=True")

        final_answer, hops = rag_system.multi_hop_qa(question, max_hops=3)

        # Calculate GCT metrics
        gct_score, hop_metrics = rag_system.calculate_gct_metrics(hops)

        results.append({
            'question': question,
            'predicted_answer': final_answer,
            'gold_answer': gold_answer,
            'num_hops': len(hops),
            'subquestions': [h.get('subquestion', h.get('query', '')) for h in hops],
            'gct_score': float(gct_score),
            'hop_metrics': hop_metrics,
            'hops': hops
        })

        print(f"Predicted: {final_answer}")
        print(f"Gold Answer: {gold_answer}")
        print(f"GCT Score: {gct_score:.4f}\n")

    return results


if __name__ == "__main__":
    # Load MuSiQue data
    print("Loading MuSiQue dataset...")
    documents, examples = load_musique_data('musique/musique_train_5.json')
    print(f"Loaded {len(examples)} examples.\n")

    # Evaluate on examples with per-sample embeddings
    # Each sample will use only its own documents for embedding
    results = evaluate_on_musique(examples, num_examples=5, per_sample_embedding=True)

    # Save results
    try:
        with open('rag_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to rag_results.json")
    except IOError as e:
        print(f"\nWarning: Failed to save results to rag_results.json: {e}")

    # Calculate average metrics
    avg_hops = np.mean([r['num_hops'] for r in results])
    avg_gct = np.mean([r['gct_score'] for r in results])

    print(f"Evaluated {len(results)} examples")
    print(f"Average hops: {avg_hops:.2f}")
    print(f"Average GCT score: {avg_gct:.4f}")
