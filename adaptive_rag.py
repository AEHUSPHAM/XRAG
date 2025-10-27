"""
Adaptive RAG - Graph-based implementation for multi-hop question answering.

Key features:
1. Graph structure: queries are nodes, decomposition creates edges to child nodes
2. Single-document citation per leaf node answer
3. Dynamic query decomposition (complex queries become parent nodes)
4. Retry retrieval once before re-planning
5. DFS (Depth-First Search) traversal strategy
6. Graph visualization capabilities
"""

from simple_rag import SimpleRAG
from adaptive_prompt import (
    get_placeholder_rewrite_prompt,
    get_synthesis_prompt,
    get_final_answer_prompt,
    get_single_doc_answer_prompt,
    get_replan_prompt
)
import uuid
import json
import re
import difflib

# Configuration constants
PLACEHOLDER_KEYWORD_SCORE = 1
PLACEHOLDER_ANSWER_MATCH_SCORE = 3
RETRY_DOC_INCREMENT = 2
MIN_KEYWORD_LENGTH = 2
MAX_ANSWER_PREVIEW_LENGTH = 60
MAX_QUERY_LABEL_LENGTH = 40
MAX_DECOMPOSITION_DEPTH = 5  # Prevent infinite recursion
DEFAULT_MAX_REPLANS = 3
DEFAULT_TOP_K = 3


class QueryNode:
    """
    Node in the query decomposition graph.

    - Leaf nodes: answered from a single document
    - Non-leaf nodes: complex queries decomposed into children
    """

    def __init__(self, query, parent_id=None, depth=0, original_query=None, dependencies=None):
        """
        Initialize a query node.

        Args:
            query: The question/sub-question (may contain bracketed placeholders like [the Python creator], [the conquered region])
            parent_id: ID of parent node (None for root)
            depth: Depth in the tree (0 for root)
            original_query: Original query with placeholders (before replacement)
            dependencies: Dict mapping placeholder -> node_id (e.g., {'[the Python creator]': 'node_abc'})
        """
        self.id = str(uuid.uuid4())[:8]  # Short unique ID
        self.query = query  # Current query (placeholders may be replaced)
        self.original_query = original_query or query  # Original with placeholders
        self.parent_id = parent_id
        self.children = []  # List of child QueryNode objects
        self.depth = depth

        # Dependency tracking
        self.dependencies = dependencies or {}  # {'[placeholder]': node_id, ...}
        self.depends_on = []  # List of node IDs this depends on

        # Answering fields (for leaf nodes)
        self.answer = None
        self.reasoning = None
        self.cited_from = None
        self.retrieved_docs = []
        self.retrieved_doc_ids = set()  # Track IDs of retrieved docs to avoid duplicates

        # Node status
        self.is_leaf = True  # Becomes False if decomposed into children
        self.failed = False  # True if max retries reached
        self.processed = False  # True once node is fully processed
        self.retry_count = 0  # Track number of retries

        # Answer tracking for loop detection
        self.previous_answer = None  # Store previous answer to detect if stuck
        self.replan_count = 0  # Track number of re-planning attempts

        # Cache for optimization
        self._placeholders_cache = None  # Cache extracted placeholders

    def add_children(self, child_nodes):
        """Add child nodes (makes this a non-leaf node)."""
        self.children.extend(child_nodes)
        self.is_leaf = False

    def to_dict(self):
        """Convert node to dictionary for serialization."""
        return {
            'id': self.id,
            'query': self.query,
            'original_query': self.original_query,
            'parent_id': self.parent_id,
            'depth': self.depth,
            'dependencies': self.dependencies,
            'depends_on': self.depends_on,
            'answer': self.answer,
            'reasoning': self.reasoning,
            'cited_from': self.cited_from,
            'is_leaf': self.is_leaf,
            'failed': self.failed,
            'num_retrieved_docs': len(self.retrieved_docs),
            'retrieved_doc_ids': [doc['id'] for doc in self.retrieved_docs] if self.retrieved_docs else [],
            'children_ids': [child.id for child in self.children]
        }


class AdaptiveRAG(SimpleRAG):
    """
    Graph-based Adaptive RAG system.

    Builds a query decomposition graph where:
    - Root = original question
    - Leaf nodes = queries answerable from 1 document
    - Non-leaf nodes = complex queries decomposed into children
    """

    def __init__(self, documents, max_tokens=2000, top_k=3,
                 decompose_temp=0.7, answer_temp=0.3, auto_index=True,
                 max_depth=MAX_DECOMPOSITION_DEPTH, strict_single_doc=False,
                 enable_replan=True, similarity_threshold=0.85):
        """
        Initialize Adaptive RAG system.

        Args:
            documents: list of dicts with 'id' and 'text' keys
            max_tokens: maximum tokens for LLM generation
            top_k: number of documents to retrieve
            decompose_temp: temperature for question decomposition
            answer_temp: temperature for answer generation
            auto_index: whether to automatically index documents on init
            max_depth: maximum decomposition depth to prevent infinite recursion
            strict_single_doc: if True, enforce single-document citation per answer
            enable_replan: if True, allow re-planning when stuck
            similarity_threshold: threshold for detecting answer loops (0-1)
        """
        super().__init__(documents, max_tokens, top_k, decompose_temp, answer_temp, auto_index)
        self.max_depth = max_depth
        self.llm_call_count = 0  # Track LLM calls
        self._context_cache = {}  # Cache context for nodes
        self.strict_single_doc = strict_single_doc  # Enforce single-doc citation
        self.enable_replan = enable_replan  # Allow re-planning
        self.similarity_threshold = similarity_threshold  # Loop detection threshold

    def _track_llm_call(self, prompt, max_tokens, temperature):
        """
        Wrapper for LLM calls to track usage.

        Args:
            prompt: The prompt to send to LLM
            max_tokens: Maximum tokens for generation
            temperature: Temperature for generation

        Returns:
            LLM response string
        """
        self.llm_call_count += 1
        try:
            response = self.llm.generate(prompt, max_tokens=max_tokens, temperature=temperature)
            return response if response else ""
        except Exception as e:
            print(f"  ⚠ LLM call failed: {str(e)}")
            return ""

    def _parse_json_response(self, response, fallback_dict=None):
        """
        Robust JSON parsing from LLM responses.

        Args:
            response: LLM response string
            fallback_dict: Default dict to return if parsing fails

        Returns:
            Parsed dict or fallback_dict
        """
        if not response or not response.strip():
            return fallback_dict or {}

        try:
            # Try direct JSON parse first
            return json.loads(response.strip())
        except json.JSONDecodeError:
            pass

        try:
            # Try to extract JSON from markdown code blocks
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(1))
        except (json.JSONDecodeError, AttributeError):
            pass

        try:
            # Try to find any JSON object in the response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except (json.JSONDecodeError, AttributeError):
            pass

        # Complete fallback
        print(f"  ⚠ Failed to parse JSON from response: {response[:100]}...")
        return fallback_dict or {}

    def _extract_placeholders(self, query):
        """
        Extract placeholders from query with caching.

        Args:
            query: Question text (e.g., "Who was ordered to force assault into [the conquered region]?")

        Returns:
            list of placeholders (e.g., ['[the conquered region]'])
        """
        # Match text within square brackets (e.g., [the Python creator], [the conquered region])
        placeholders = re.findall(r'\[([^\]]+)\]', query)
        # Return with brackets for easier replacement later
        return [f'[{p}]' for p in placeholders]

    def _replace_placeholders(self, query, sibling_nodes, current_node):
        """
        Use LLM to rewrite query by replacing bracketed placeholders with actual answers.

        Args:
            query: Question with placeholders (e.g., "Who ordered assault into [the conquered region]?")
            sibling_nodes: List of QueryNode objects that are siblings
            current_node: The current node being processed (to exclude from context)

        Returns:
            tuple: (resolved_query, dependencies_dict)
                resolved_query: Query with placeholders replaced by LLM
                dependencies_dict: {placeholder: node_id, ...}
        """
        placeholders = self._extract_placeholders(query)
        if not placeholders:
            return query, {}

        # Build context of previous answers and match placeholders
        # Use LLM to intelligently match placeholders to sibling answers
        context_lines = []
        available_siblings = []

        for i, sibling in enumerate(sibling_nodes):
            # Only include siblings that have been answered AND are not the current node
            if sibling.answer and sibling.id != current_node.id and not sibling.failed:
                context_lines.append(f"Sub-question {i+1}: {sibling.query}")
                context_lines.append(f"Answer {i+1}: {sibling.answer}")
                available_siblings.append(sibling)

        if not context_lines:
            return query, {}

        context_section = "\n".join(context_lines)

        # Use LLM to identify which placeholders correspond to which previous answers
        # and rewrite the query
        placeholder_list = ", ".join(placeholders)
        rewrite_prompt = get_placeholder_rewrite_prompt(context_section, query, placeholder_list)

        resolved_query = self._track_llm_call(rewrite_prompt, max_tokens=300, temperature=0.1)

        if not resolved_query or resolved_query.strip() == "":
            # Fallback: try simple matching based on similarity
            print(f"  ⚠ LLM failed to resolve placeholders, using fallback matching")
            return self._fallback_placeholder_resolution(query, placeholders, available_siblings, current_node)
        else:
            resolved_query = resolved_query.strip()
            # Try to infer dependencies by checking which sibling answers were used
            dependencies = self._infer_dependencies(placeholders, available_siblings, resolved_query)
            return resolved_query, dependencies

    def _fallback_placeholder_resolution(self, query, placeholders, available_siblings, _current_node):
        """
        Fallback method for placeholder resolution when LLM fails.

        Args:
            query: Original query with placeholders
            placeholders: List of placeholder strings
            available_siblings: List of sibling nodes with answers
            current_node: Current node being processed

        Returns:
            tuple: (resolved_query, dependencies_dict)
        """
        resolved_query = query
        dependencies = {}

        for placeholder in placeholders:
            placeholder_desc = placeholder.lower().strip('[]')
            best_match = None
            best_score = 0

            for sibling in available_siblings:
                # Score based on keyword overlap between placeholder and sibling query
                score = 0
                sibling_query_lower = sibling.query.lower()

                for word in placeholder_desc.split():
                    if len(word) > MIN_KEYWORD_LENGTH:
                        if word in sibling_query_lower:
                            score += PLACEHOLDER_KEYWORD_SCORE

                if score > best_score:
                    best_score = score
                    best_match = sibling

            if best_match:
                resolved_query = resolved_query.replace(placeholder, best_match.answer)
                dependencies[placeholder] = best_match.id
                print(f"  ↳ Matched '{placeholder}' to sibling answer (score: {best_score})")
            else:
                print(f"  ⚠ Could not resolve placeholder: {placeholder}")

        return resolved_query, dependencies

    def _calculate_answer_similarity(self, answer1, answer2):
        """
        Calculate similarity between two answers to detect loops.

        Args:
            answer1: First answer string
            answer2: Second answer string

        Returns:
            float: Similarity score between 0 and 1
        """
        if not answer1 or not answer2:
            return 0.0

        # Normalize answers
        a1 = answer1.lower().strip()
        a2 = answer2.lower().strip()

        # Use difflib's sequence matcher
        matcher = difflib.SequenceMatcher(None, a1, a2)
        return matcher.ratio()

    def _is_answer_stuck(self, current_answer, previous_answer):
        """
        Check if the answer is stuck (very similar to previous attempt).

        Args:
            current_answer: Current answer
            previous_answer: Previous answer

        Returns:
            bool: True if answers are too similar (likely stuck)
        """
        if not previous_answer:
            return False

        similarity = self._calculate_answer_similarity(current_answer, previous_answer)
        return similarity >= self.similarity_threshold

    def generate_single_doc_answer(self, query, context_docs, previous_answers=None):
        """
        Generate answer with STRICT single-document citation.
        If multiple documents needed, returns sub-queries for breakdown.

        Args:
            query: The sub-question to answer
            context_docs: List of retrieved documents
            previous_answers: List of previous Q&A pairs for context

        Returns:
            dict with keys:
                - needs_breakdown: Boolean indicating if breakdown needed
                - sub_queries: List of sub-queries (if needs_breakdown=True)
                - answer: The answer text (if needs_breakdown=False)
                - cited_from: Single document ID (if needs_breakdown=False)
                - reasoning: Thinking process
                - has_info: Boolean indicating if enough information was found
        """
        # Combine retrieved documents into context with IDs
        context = "\n\n".join([f"Document {doc['id']}: {doc['text']}" for doc in context_docs])

        # Add previous answers if available
        previous_context = ""
        if previous_answers:
            previous_context = "\n\nPrevious answers:\n" + "\n".join([
                f"Q: {qa['query']}\nA: {qa['answer']}" for qa in previous_answers
            ])

        prompt = get_single_doc_answer_prompt(context, query, previous_context)

        response = self._track_llm_call(prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

        # Handle None or empty response
        if not response:
            print("  ⚠ Empty response from LLM for single-doc answer generation")
            return {
                "needs_breakdown": False,
                "answer": "Unable to generate answer",
                "cited_from": None,
                "reasoning": "No response from LLM",
                "has_info": False
            }

        # Parse JSON response
        fallback = {
            "needs_breakdown": False,
            "answer": response.strip(),
            "cited_from": context_docs[0]['id'] if context_docs else None,
            "reasoning": "Failed to parse JSON - used fallback",
            "has_info": "not enough information" not in response.lower()
        }

        result = self._parse_json_response(response, fallback)

        # Validate result structure
        if result.get('needs_breakdown'):
            # Ensure sub_queries exists
            if 'sub_queries' not in result or not result['sub_queries']:
                result['needs_breakdown'] = False
                result['answer'] = "Unable to break down query"
                result['has_info'] = False
        else:
            # Ensure answer and cited_from exist
            if 'answer' not in result:
                result['answer'] = "Unable to generate answer"
            if 'cited_from' not in result:
                result['cited_from'] = context_docs[0]['id'] if context_docs else None

        # Ensure required keys
        if 'reasoning' not in result:
            result['reasoning'] = "No reasoning provided"
        if 'has_info' not in result:
            result['has_info'] = "not enough information" not in result.get('answer', '').lower()

        return result

    def _infer_dependencies(self, placeholders, available_siblings, resolved_query):
        """
        Infer dependencies by checking which sibling answers were used in resolution.

        Args:
            placeholders: List of placeholder strings
            available_siblings: List of sibling nodes with answers
            resolved_query: The resolved query text

        Returns:
            dict: {placeholder: node_id, ...}
        """
        dependencies = {}

        for placeholder in placeholders:
            placeholder_desc = placeholder.lower().strip('[]')
            best_match = None
            best_score = 0

            for sibling in available_siblings:
                score = 0
                sibling_query_lower = sibling.query.lower()

                # Check keyword overlap
                for word in placeholder_desc.split():
                    if len(word) > MIN_KEYWORD_LENGTH:
                        if word in sibling_query_lower:
                            score += PLACEHOLDER_KEYWORD_SCORE

                # Boost score if sibling's answer appears in resolved query
                if sibling.answer.lower() in resolved_query.lower():
                    score += PLACEHOLDER_ANSWER_MATCH_SCORE

                if score > best_score:
                    best_score = score
                    best_match = sibling

            if best_match and best_score > 0:
                dependencies[placeholder] = best_match.id

        return dependencies

    def answer_question(self, question, max_replans=DEFAULT_MAX_REPLANS):
        """
        Answer question using graph-based adaptive decomposition with DFS traversal.

        Builds a query graph where:
        - Complex queries become parent nodes with edges to simpler child queries
        - Leaf nodes are answered from single documents
        - Non-leaf answers are synthesized from children

        Args:
            question: The question to answer
            max_replans: Maximum number of re-planning attempts per node

        Returns:
            tuple: (final_answer, graph_structure, final_reasoning, initial_decomposition)
        """
        print(f"Question: {question}\n")
        print(f"Strategy: DFS (Depth-First Search)\n")
        print(f"Max depth: {self.max_depth}, Max replans: {max_replans}\n")

        # Reset tracking
        self.llm_call_count = 0
        self._context_cache = {}

        # Step 1: Initial decomposition - create root and first level nodes
        print("--- DECOMPOSING QUESTION ---")
        initial_sub_queries = self.decompose_question(question)
        print(f"Sub-queries: {initial_sub_queries}\n")

        # Create root node (represents the original question)
        root = QueryNode(question, parent_id=None, depth=0)

        # Create first-level child nodes (keep placeholders for now)
        level_1_nodes = []
        for sub_q in initial_sub_queries:
            node = QueryNode(
                query=sub_q,  # Keep placeholders initially
                parent_id=root.id,
                depth=1,
                original_query=sub_q
            )
            level_1_nodes.append(node)

        root.add_children(level_1_nodes)

        # Node registry: maps node_id -> QueryNode
        nodes = {root.id: root}
        for node in level_1_nodes:
            nodes[node.id] = node

        # Step 2: Process nodes using DFS
        self._process_dfs(root, nodes, max_replans)

        # Step 3: Synthesize answers bottom-up (from leaves to root)
        print("\n--- SYNTHESIZING ANSWERS ---")
        self._synthesize_answers(root, nodes)

        # Step 4: Generate final answer
        print("\n--- GENERATING FINAL ANSWER ---")
        final_answer, final_reasoning = self._generate_final_answer(question, root, nodes)

        print(f"Final Answer: {final_answer}")
        print(f"Reasoning: {final_reasoning}\n")

        # Build graph structure for output
        graph_structure = self._build_graph_structure(root, nodes)

        # Add LLM call count to output
        print(f"\n{'='*80}")
        print(f"SUMMARY")
        print(f"{'='*80}")
        print(f"Total LLM calls: {self.llm_call_count}")
        print(f"Total nodes: {graph_structure['metrics']['total_nodes']}")
        print(f"Leaf nodes: {graph_structure['metrics']['leaf_nodes']}")
        print(f"Failed nodes: {graph_structure['metrics']['failed_nodes']}")
        print(f"Max depth: {graph_structure['metrics']['max_depth']}")
        print(f"{'='*80}\n")

        return final_answer, graph_structure, final_reasoning, initial_sub_queries

    def get_llm_call_count(self):
        """
        Get the number of LLM calls made during the last question answering session.

        Returns:
            int: Number of LLM calls
        """
        return self.llm_call_count

    def reset_llm_call_count(self):
        """Reset the LLM call counter."""
        self.llm_call_count = 0

    def _process_dfs(self, root, nodes, max_replans):
        """
        Process query graph using Depth-First Search.

        When a node needs decomposition, immediately process its children
        before moving to siblings.
        """
        print("--- PROCESSING NODES (DFS) ---\n")

        def process_node(node):
            """Recursively process a node and its children."""
            if node.processed:
                return

            # Replace placeholders before processing
            parent = nodes.get(node.parent_id)
            if parent:
                siblings = parent.children
                resolved_query, dependencies = self._replace_placeholders(node.original_query, siblings, node)

                if dependencies:
                    print(f"{'  ' * node.depth}[Depth {node.depth}] Resolving placeholders:")
                    print(f"{'  ' * node.depth}  Original: {node.original_query}")
                    print(f"{'  ' * node.depth}  Resolved: {resolved_query}")
                    node.query = resolved_query
                    node.dependencies = dependencies
                    node.depends_on = list(dependencies.values())

            print(f"{'  ' * node.depth}[Depth {node.depth}] Processing: {node.query}")

            # Try to answer this node
            result = self._attempt_answer(node, nodes, max_replans)

            if result['needs_decomposition']:
                # Create child nodes (keep placeholders, will resolve during processing)
                child_queries = result['sub_queries']
                print(f"{'  ' * node.depth}→ Decomposing into {len(child_queries)} children")

                child_nodes = [
                    QueryNode(
                        query=sub_q,  # Keep placeholders initially
                        parent_id=node.id,
                        depth=node.depth + 1,
                        original_query=sub_q
                    )
                    for sub_q in child_queries
                ]

                node.add_children(child_nodes)

                # Add to registry
                for child in child_nodes:
                    nodes[child.id] = child

                # Recursively process children (DFS)
                for child in child_nodes:
                    process_node(child)

            node.processed = True

        # Start DFS from root's children
        for child in root.children:
            process_node(child)

        root.processed = True

    def _attempt_answer(self, node, nodes, max_replans):
        """
        Attempt to answer a query node with improved retry logic.

        Returns:
            dict with keys:
                - needs_decomposition: bool
                - sub_queries: list (if decomposition needed)
        """
        # Check depth limit to prevent infinite recursion
        if node.depth >= self.max_depth:
            print(f"{'  ' * node.depth}  ⚠ Max depth ({self.max_depth}) reached. Cannot decompose further.")
            # Try to answer with available docs
            previous_answers = self._get_context_answers(node, nodes)
            retrieved_docs = self.retrieve(node.query, top_k=self.top_k * 2)  # Get more docs
            result = self.generate_structured_answer(node.query, retrieved_docs, previous_answers)

            node.answer = result.get('answer', 'Unable to answer - max depth reached')
            node.reasoning = result.get('reasoning', 'Max depth limit reached')
            node.cited_from = result.get('cited_from')
            node.retrieved_docs = retrieved_docs
            node.failed = not result.get('has_info', False)
            return {'needs_decomposition': False}

        while node.retry_count <= max_replans:
            # Get previous answers from ancestors and siblings
            previous_answers = self._get_context_answers(node, nodes)

            # Retrieve documents (excluding already retrieved ones)
            current_top_k = self.top_k + (node.retry_count * RETRY_DOC_INCREMENT)
            retrieved_docs = self.retrieve(node.query, top_k=current_top_k)

            # Track retrieved document IDs
            new_doc_ids = {doc['id'] for doc in retrieved_docs}
            if new_doc_ids == node.retrieved_doc_ids and node.retry_count > 0:
                print(f"{'  ' * node.depth}  ⚠ No new documents found, stopping retries")
                node.failed = True
                node.answer = "Not enough information"
                node.reasoning = "No new documents available"
                return {'needs_decomposition': False}

            node.retrieved_doc_ids = new_doc_ids
            print(f"{'  ' * node.depth}  Retrieved {len(retrieved_docs)} docs (top_k={current_top_k})")

            # Choose answer generation method based on strict_single_doc mode
            if self.strict_single_doc:
                result = self.generate_single_doc_answer(node.query, retrieved_docs, previous_answers)

                # Check if LLM requested breakdown
                if result.get('needs_breakdown') and result.get('sub_queries'):
                    if node.depth < self.max_depth - 1:
                        print(f"{'  ' * node.depth}  → LLM requested breakdown (strict single-doc mode)")
                        return {
                            'needs_decomposition': True,
                            'sub_queries': result['sub_queries']
                        }
                    else:
                        print(f"{'  ' * node.depth}  ⚠ Breakdown requested but near max depth")
            else:
                result = self.generate_structured_answer(node.query, retrieved_docs, previous_answers)

                # Check if decomposition is needed (only if not at max depth)
                if result['sub_queries'] and len(result['sub_queries']) > 1:
                    if node.depth < self.max_depth - 1:  # Leave room for one more level
                        return {
                            'needs_decomposition': True,
                            'sub_queries': result['sub_queries']
                        }
                    else:
                        print(f"{'  ' * node.depth}  ⚠ LLM suggested decomposition but near max depth, answering directly")

            # Check if we have enough information
            has_info = result.get('has_info', False)
            answer_lower = result.get('answer', '').lower()
            is_insufficient = not has_info or "not enough information" in answer_lower

            # Check for answer loop (stuck in same answer)
            if node.previous_answer and self.enable_replan:
                if self._is_answer_stuck(result.get('answer', ''), node.previous_answer):
                    print(f"{'  ' * node.depth}  ⚠ Answer loop detected (similarity: {self._calculate_answer_similarity(result.get('answer', ''), node.previous_answer):.2f})")
                    is_insufficient = True

            if is_insufficient:
                node.retry_count += 1

                if node.retry_count > max_replans:
                    # Try re-planning before giving up
                    if self.enable_replan and node.replan_count < 1 and node.depth < self.max_depth - 1:
                        print(f"{'  ' * node.depth}  → Attempting re-planning (attempt {node.replan_count + 1})...")

                        # Gather context for re-planning
                        parent = nodes.get(node.parent_id)
                        attempted_sub_queries = []
                        failed_attempts = []

                        if parent:
                            # Collect sibling queries and failures
                            for sibling in parent.children:
                                if sibling.id != node.id:
                                    attempted_sub_queries.append(sibling.query)
                                    if sibling.failed:
                                        failed_attempts.append(f"{sibling.query}: {sibling.reasoning}")

                        # Add current node's failure
                        attempted_sub_queries.append(node.query)
                        failed_attempts.append(f"{node.query}: Insufficient information after {node.retry_count} retrieval attempts")

                        # Summarize retrieved context
                        retrieved_context = f"Retrieved {len(retrieved_docs)} documents across {node.retry_count} attempts. "
                        if node.retrieved_docs:
                            doc_ids = [doc['id'] for doc in node.retrieved_docs[:3]]
                            retrieved_context += f"Sample doc IDs: {', '.join(doc_ids)}"

                        # Call replan prompt
                        replan_prompt = get_replan_prompt(
                            node.query,
                            attempted_sub_queries,
                            failed_attempts,
                            retrieved_context
                        )

                        response = self._track_llm_call(
                            replan_prompt,
                            max_tokens=self.max_tokens,
                            temperature=self.decompose_temp
                        )

                        replan_result = self._parse_json_response(response, {})

                        # Check if we got valid sub-queries
                        if replan_result.get('sub_queries') and len(replan_result.get('sub_queries', [])) > 0:
                            node.replan_count += 1
                            print(f"{'  ' * node.depth}  ✓ Re-planning successful: {len(replan_result['sub_queries'])} new sub-queries")
                            print(f"{'  ' * node.depth}  Strategy: {replan_result.get('new_strategy', 'No strategy provided')}")

                            return {
                                'needs_decomposition': True,
                                'sub_queries': replan_result['sub_queries']
                            }
                        else:
                            print(f"{'  ' * node.depth}  ⚠ Re-planning failed - no valid sub-queries generated")

                    # No replan possible or replan failed, mark as failed
                    print(f"{'  ' * node.depth}  ⚠ Max replans ({max_replans}) reached. Marking as failed.")
                    node.answer = "Not enough information"
                    node.reasoning = f"Max replans reached after {node.retry_count} attempts - insufficient information"
                    node.cited_from = None
                    node.failed = True
                    node.retrieved_docs = retrieved_docs
                    return {'needs_decomposition': False}

                # Store current answer for loop detection
                node.previous_answer = result.get('answer', '')
                print(f"{'  ' * node.depth}  ⚠ Not enough info. Retry {node.retry_count}/{max_replans}")
                continue

            # Success - store answer
            answer_preview = result['answer'][:100] + '...' if len(result['answer']) > 100 else result['answer']
            print(f"{'  ' * node.depth}  ✓ Answer: {answer_preview}")
            print(f"{'  ' * node.depth}  ✓ Cited from: {result['cited_from']}")

            node.answer = result['answer']
            node.reasoning = result.get('reasoning', 'No reasoning provided')
            node.cited_from = result['cited_from']
            node.retrieved_docs = retrieved_docs
            node.failed = False

            return {'needs_decomposition': False}

        # Should not reach here, but just in case
        return {'needs_decomposition': False}

    def _get_context_answers(self, node, nodes):
        """
        Get answers from already-processed nodes for context with caching.

        Args:
            node: Current node
            nodes: Dict of all nodes

        Returns:
            List of {'query': ..., 'answer': ...} dicts
        """
        # Check cache first
        if node.id in self._context_cache:
            return self._context_cache[node.id]

        previous_answers = []

        # Traverse up to root and collect sibling answers
        current = node
        visited = set()  # Prevent infinite loops

        while current.parent_id and current.parent_id not in visited:
            visited.add(current.parent_id)
            parent = nodes.get(current.parent_id)

            if parent:
                # Add answers from processed siblings (excluding failed nodes)
                for sibling in parent.children:
                    if sibling.id != node.id and sibling.answer and not sibling.failed:
                        previous_answers.append({
                            'query': sibling.query,
                            'answer': sibling.answer
                        })
                current = parent
            else:
                break

        # Cache the result
        self._context_cache[node.id] = previous_answers
        return previous_answers

    def _synthesize_answers(self, root, _nodes):
        """
        Synthesize answers for non-leaf nodes from their children.
        Bottom-up traversal with improved error handling.
        """
        def synthesize_node(node):
            """Recursively synthesize answer from children."""
            if node.is_leaf:
                # Leaf node already has an answer
                return

            # First, ensure all children have answers
            for child in node.children:
                synthesize_node(child)

            # Collect child answers (excluding failed nodes)
            child_context = "\n".join([
                f"Q: {child.query}\nA: {child.answer}"
                for child in node.children
                if child.answer and not child.failed
            ])

            if not child_context:
                node.answer = "Unable to answer - no child answers available"
                node.reasoning = "Synthesis failed - all children failed"
                node.failed = True
                return

            # Synthesize answer from children
            synthesis_prompt = get_synthesis_prompt(node.query, child_context)

            response = self._track_llm_call(synthesis_prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

            # Parse response with robust error handling
            result = self._parse_json_response(response, {
                'answer': response.strip() if response else "Unable to synthesize",
                'reasoning': 'Synthesis attempted'
            })

            node.answer = result.get('answer', response.strip() if response else "Unable to synthesize")
            node.reasoning = result.get('reasoning', 'Synthesized from children')

            # Truncate for display
            query_preview = node.query[:80] + '...' if len(node.query) > 80 else node.query
            answer_preview = node.answer[:100] + '...' if len(node.answer) > 100 else node.answer
            print(f"{'  ' * node.depth}[Synthesized] {query_preview} → {answer_preview}")

        # Synthesize for root's children first
        for child in root.children:
            synthesize_node(child)

    def _generate_final_answer(self, question, root, _nodes):
        """
        Generate final answer from the root node's children with improved error handling.

        Args:
            question: Original question
            root: Root node
            nodes: Dict of all nodes

        Returns:
            tuple: (final_answer, final_reasoning)
        """
        # Collect all root-level child answers (excluding failed ones)
        successful_children = [child for child in root.children if child.answer and not child.failed]

        if not successful_children:
            return "Unable to answer the question.", "All sub-questions failed"

        final_context = "\n".join([
            f"Q: {child.query}\nA: {child.answer} (from {child.cited_from if child.is_leaf else 'synthesis'})"
            for child in successful_children
        ])

        final_prompt = get_final_answer_prompt(question, final_context)

        response = self._track_llm_call(final_prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

        # Parse response with robust error handling
        if not response:
            final_answer = successful_children[-1].answer
            final_reasoning = "No LLM response, using last sub-answer as fallback"
        else:
            result = self._parse_json_response(response, {
                'final_answer': response.strip(),
                'reasoning': 'Failed to parse reasoning from LLM response'
            })

            final_answer = result.get('final_answer', '').strip()
            final_reasoning = result.get('reasoning', '').strip()

            # Fallback if parsing failed
            if not final_answer:
                final_answer = successful_children[-1].answer
                final_reasoning = "JSON parsing fallback - using last sub-answer"

        return final_answer, final_reasoning

    def _build_graph_structure(self, root, nodes):
        """
        Build graph structure for output/visualization.

        Returns:
            dict with:
                - nodes: list of node dicts
                - edges: list of edge dicts (decomposition and dependency)
                - metrics: graph statistics
        """
        node_list = []
        edges = []

        def traverse(node):
            node_list.append(node.to_dict())

            # Decomposition edges (parent → child)
            for child in node.children:
                edges.append({
                    'from': node.id,
                    'to': child.id,
                    'type': 'decomposition'
                })
                traverse(child)

            # Dependency edges (referenced node → dependent node)
            for dep_node_id in node.depends_on:
                edges.append({
                    'from': dep_node_id,
                    'to': node.id,
                    'type': 'dependency'
                })

        traverse(root)

        # Calculate metrics
        leaf_nodes = [n for n in nodes.values() if n.is_leaf]
        failed_nodes = [n for n in nodes.values() if n.failed]
        dependent_nodes = [n for n in nodes.values() if n.depends_on]
        max_depth = max(n.depth for n in nodes.values()) if nodes else 0

        return {
            'nodes': node_list,
            'edges': edges,
            'metrics': {
                'total_nodes': len(nodes),
                'leaf_nodes': len(leaf_nodes),
                'failed_nodes': len(failed_nodes),
                'dependent_nodes': len(dependent_nodes),
                'max_depth': max_depth,
                'total_edges': len(edges)
            }
        }

    def visualize_graph(self, graph_structure, output_path=None, format='text'):
        """
        Visualize the query decomposition graph.

        Args:
            graph_structure: Graph structure from answer_question
            output_path: Path to save visualization (optional)
            format: 'text', 'json', or 'mermaid'

        Returns:
            str: Visualization string
        """
        if format == 'text':
            return self._visualize_text(graph_structure, output_path)
        elif format == 'json':
            return self._visualize_json(graph_structure, output_path)
        elif format == 'mermaid':
            return self._visualize_mermaid(graph_structure, output_path)
        else:
            raise ValueError(f"Unknown format: {format}")

    def _visualize_text(self, graph_structure, output_path=None):
        """Create ASCII tree visualization."""
        nodes_dict = {n['id']: n for n in graph_structure['nodes']}
        root = [n for n in graph_structure['nodes'] if n['parent_id'] is None][0]

        lines = []

        def render_node(node_id, prefix='', is_last=True):
            node = nodes_dict[node_id]

            # Node symbol
            if node['is_leaf']:
                symbol = '✓' if not node['failed'] else '✗'
            else:
                symbol = '⊕'  # Non-leaf (synthesized)

            # Connection line
            connector = '└── ' if is_last else '├── '

            # Node info
            answer_preview = (node['answer'][:MAX_ANSWER_PREVIEW_LENGTH] + '...') if node['answer'] and len(node['answer']) > MAX_ANSWER_PREVIEW_LENGTH else node['answer']
            lines.append(f"{prefix}{connector}{symbol} {node['query']}")
            if node['answer']:
                lines.append(f"{prefix}{'    ' if is_last else '│   '}   → {answer_preview}")

            # Render children
            children = [n['id'] for n in graph_structure['nodes'] if n['parent_id'] == node_id]
            for i, child_id in enumerate(children):
                child_prefix = prefix + ('    ' if is_last else '│   ')
                render_node(child_id, child_prefix, i == len(children) - 1)

        lines.append(f"\n{'='*80}")
        lines.append("QUERY DECOMPOSITION GRAPH")
        lines.append(f"{'='*80}\n")
        lines.append(f"Root: {root['query']}\n")

        # Render children of root
        children = [n['id'] for n in graph_structure['nodes'] if n['parent_id'] == root['id']]
        for i, child_id in enumerate(children):
            render_node(child_id, '', i == len(children) - 1)

        lines.append(f"\n{'='*80}")
        lines.append("METRICS")
        lines.append(f"{'='*80}")
        for key, value in graph_structure['metrics'].items():
            lines.append(f"{key}: {value}")

        output = '\n'.join(lines)

        if output_path:
            with open(output_path, 'w') as f:
                f.write(output)

        return output

    def _visualize_json(self, graph_structure, output_path=None):
        """Save graph as JSON."""
        output = json.dumps(graph_structure, indent=2)

        if output_path:
            with open(output_path, 'w') as f:
                f.write(output)

        return output

    def _visualize_mermaid(self, graph_structure, output_path=None):
        """Create Mermaid diagram syntax with dependency edges."""
        lines = ['graph TD']

        # Add nodes
        for node in graph_structure['nodes']:
            node_id = node['id']
            # Show original query with placeholders if it has dependencies
            if node.get('dependencies'):
                label = node['original_query'][:MAX_QUERY_LABEL_LENGTH] + '...' if len(node['original_query']) > MAX_QUERY_LABEL_LENGTH else node['original_query']
            else:
                label = node['query'][:MAX_QUERY_LABEL_LENGTH] + '...' if len(node['query']) > MAX_QUERY_LABEL_LENGTH else node['query']

            # Choose shape based on node type
            if node['is_leaf']:
                if node['failed']:
                    shape = f'{node_id}["{label} ✗"]'
                    lines.append(f'    {shape}')
                    lines.append(f'    style {node_id} fill:#ffcccc')
                else:
                    shape = f'{node_id}["{label} ✓"]'
                    lines.append(f'    {shape}')
                    lines.append(f'    style {node_id} fill:#ccffcc')
            else:
                shape = f'{node_id}{{"{label}"}}'
                lines.append(f'    {shape}')
                lines.append(f'    style {node_id} fill:#cce5ff')

        # Add edges with different styles for decomposition vs dependency
        for edge in graph_structure['edges']:
            if edge['type'] == 'decomposition':
                lines.append(f'    {edge["from"]} --> {edge["to"]}')
            elif edge['type'] == 'dependency':
                # Dashed line for dependencies
                lines.append(f'    {edge["from"]} -.->|uses answer| {edge["to"]}')

        output = '\n'.join(lines)

        if output_path:
            with open(output_path, 'w') as f:
                f.write(output)

        return output

