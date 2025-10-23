"""
Adaptive RAG - Graph-based implementation for multi-hop question answering.

Key features:
1. Graph structure: queries are nodes, decomposition creates edges to child nodes
2. Single-document citation per leaf node answer
3. Dynamic query decomposition (complex queries become parent nodes)
4. Retry retrieval once before re-planning
5. Support for both DFS and BFS traversal
6. Graph visualization capabilities
"""

from simple_rag import SimpleRAG
import uuid
import json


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

        # Node status
        self.is_leaf = True  # Becomes False if decomposed into children
        self.failed = False  # True if max retries reached
        self.processed = False  # True once node is fully processed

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
                 decompose_temp=0.7, answer_temp=0.3, auto_index=True):
        """
        Initialize Adaptive RAG system.

        Args:
            documents: list of dicts with 'id' and 'text' keys
            max_tokens: maximum tokens for LLM generation
            top_k: number of documents to retrieve
            decompose_temp: temperature for question decomposition
            answer_temp: temperature for answer generation
            auto_index: whether to automatically index documents on init
        """
        super().__init__(documents, max_tokens, top_k, decompose_temp, answer_temp, auto_index)

    def _extract_placeholders(self, query):
        """
        Extract placeholders from query.

        Args:
            query: Question text (e.g., "Who was ordered to force assault into [the conquered region]?")

        Returns:
            list of placeholders (e.g., ['[the conquered region]'])
        """
        import re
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
        for i, sibling in enumerate(sibling_nodes):
            # Only include siblings that have been answered AND are not the current node
            if sibling.answer and sibling.id != current_node.id:
                context_lines.append(f"Sub-question {i+1}: {sibling.query}")
                context_lines.append(f"Answer {i+1}: {sibling.answer}")

        if not context_lines:
            return query, {}

        context_section = "\n".join(context_lines)

        # Use LLM to identify which placeholders correspond to which previous answers
        # and rewrite the query
        placeholder_list = ", ".join(placeholders)
        rewrite_prompt = f"""Rewrite the following question to be self-contained by replacing bracketed placeholders with the actual information from the previous context.

Previous context:
{context_section}

Current question: {query}

Placeholders to replace: {placeholder_list}

Task:
1. For each bracketed placeholder (e.g., [the season Eric died in]), identify which answer from the context provides that information
2. Replace the placeholder with the specific answer or extract the relevant part from the answer
3. Make the question self-contained and clear
4. If the placeholder asks for something mentioned in an answer, extract just that part (e.g., if answer says "died in eighth season", extract "eighth season")

Output ONLY the rewritten question, nothing else.

Rewritten question:"""

        resolved_query = self.llm.generate(rewrite_prompt, max_tokens=300, temperature=0.1)

        if not resolved_query or resolved_query.strip() == "":
            # Fallback: try simple matching based on similarity
            print(f"  ⚠ LLM failed to resolve placeholders, using fallback matching")
            resolved_query = query
            dependencies = {}

            for placeholder in placeholders:
                # Try to find best matching sibling based on placeholder description
                best_match = None
                best_score = 0
                placeholder_desc = placeholder.lower().strip('[]')

                for sibling in sibling_nodes:
                    if sibling.answer and sibling.id != current_node.id:
                        # Score based on keyword overlap between placeholder and sibling query
                        score = 0
                        sibling_query_lower = sibling.query.lower()

                        for word in placeholder_desc.split():
                            if len(word) > 2:  # Skip short words
                                if word in sibling_query_lower:
                                    score += 1

                        if score > best_score:
                            best_score = score
                            best_match = sibling

                if best_match:
                    # For better replacement, try to extract relevant part from answer
                    resolved_query = resolved_query.replace(placeholder, best_match.answer)
                    dependencies[placeholder] = best_match.id
                    print(f"  ↳ Matched '{placeholder}' to sibling answer (score: {best_score})")
                else:
                    print(f"  ⚠ Could not resolve placeholder: {placeholder}")

            return resolved_query, dependencies
        else:
            resolved_query = resolved_query.strip()

            # Try to infer dependencies by checking which sibling answers were used
            dependencies = {}

            # For each placeholder, try to determine which sibling's answer was used
            for placeholder in placeholders:
                placeholder_desc = placeholder.lower().strip('[]')

                # Find sibling whose query best matches the placeholder description
                best_match = None
                best_score = 0

                for sibling in sibling_nodes:
                    if sibling.answer and sibling.id != current_node.id:
                        # Check keyword overlap
                        score = 0
                        sibling_query_lower = sibling.query.lower()

                        for word in placeholder_desc.split():
                            if len(word) > 2:  # Skip short words
                                if word in sibling_query_lower:
                                    score += 1

                        # Also check if sibling's answer appears in resolved query
                        if sibling.answer.lower() in resolved_query.lower():
                            score += 3  # Boost score if answer is in resolved query

                        if score > best_score:
                            best_score = score
                            best_match = sibling

                if best_match and best_score > 0:
                    dependencies[placeholder] = best_match.id

            return resolved_query, dependencies

    def answer_question(self, question, max_replans=3, strategy='dfs'):
        """
        Answer question using graph-based adaptive decomposition.

        Builds a query graph where:
        - Complex queries become parent nodes with edges to simpler child queries
        - Leaf nodes are answered from single documents
        - Non-leaf answers are synthesized from children

        Args:
            question: The question to answer
            max_replans: Maximum number of re-planning attempts per node
            strategy: 'dfs' (depth-first) or 'bfs' (breadth-first)

        Returns:
            tuple: (final_answer, graph_structure, final_reasoning, initial_decomposition)
        """
        print(f"Question: {question}\n")
        print(f"Strategy: {strategy.upper()}\n")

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

        # Step 2: Process nodes according to strategy
        if strategy == 'dfs':
            self._process_dfs(root, nodes, max_replans)
        elif strategy == 'bfs':
            self._process_bfs(root, nodes, max_replans)
        else:
            raise ValueError(f"Unknown strategy: {strategy}. Use 'dfs' or 'bfs'")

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

        return final_answer, graph_structure, final_reasoning, initial_sub_queries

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

    def _process_bfs(self, root, nodes, max_replans):
        """
        Process query graph using Breadth-First Search.

        Process all nodes at depth D before moving to depth D+1.
        """
        print("--- PROCESSING NODES (BFS) ---\n")

        from collections import deque
        queue = deque(root.children)

        while queue:
            node = queue.popleft()

            if node.processed:
                continue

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

                # Add to registry and queue
                for child in child_nodes:
                    nodes[child.id] = child
                    queue.append(child)

            node.processed = True

        root.processed = True

    def _attempt_answer(self, node, nodes, max_replans):
        """
        Attempt to answer a query node.

        Returns:
            dict with keys:
                - needs_decomposition: bool
                - sub_queries: list (if decomposition needed)
        """
        replan_count = 0

        while replan_count <= max_replans:
            # Get previous answers from ancestors and siblings
            previous_answers = self._get_context_answers(node, nodes)

            # Retrieve documents
            retrieved_docs = self.retrieve(node.query, top_k=self.top_k)
            print(f"{'  ' * node.depth}  Retrieved {len(retrieved_docs)} docs")

            # Generate structured answer
            result = self.generate_structured_answer(node.query, retrieved_docs, previous_answers)

            # Check if decomposition is needed
            if result['sub_queries'] and len(result['sub_queries']) > 1:
                return {
                    'needs_decomposition': True,
                    'sub_queries': result['sub_queries']
                }

            # Check if we have enough information
            if not result['has_info'] or "not enough information" in result['answer'].lower():
                print(f"{'  ' * node.depth}  ⚠ Not enough info. Retrying...")

                # Retry with more docs
                retrieved_docs = self.retrieve(node.query, top_k=self.top_k + 2)
                result = self.generate_structured_answer(node.query, retrieved_docs, previous_answers)

                # Still not enough?
                if not result['has_info'] or "not enough information" in result['answer'].lower():
                    replan_count += 1

                    if replan_count > max_replans:
                        print(f"{'  ' * node.depth}  ⚠ Max replans reached. Marking as failed.")
                        node.answer = "Not enough information"
                        node.reasoning = "Max replans reached - insufficient information"
                        node.cited_from = None
                        node.failed = True
                        node.retrieved_docs = retrieved_docs
                        return {'needs_decomposition': False}

                    print(f"{'  ' * node.depth}  ⚠ Replan {replan_count}/{max_replans}")
                    continue

            # Success - store answer
            print(f"{'  ' * node.depth}  ✓ Answer: {result['answer'][:100]}...")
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
        """Get answers from already-processed nodes for context."""
        previous_answers = []

        # Traverse up to root and collect sibling answers
        current = node
        while current.parent_id:
            parent = nodes.get(current.parent_id)
            if parent:
                # Add answers from processed siblings
                for sibling in parent.children:
                    if sibling.id != node.id and sibling.answer:
                        previous_answers.append({
                            'query': sibling.query,
                            'answer': sibling.answer
                        })
                current = parent
            else:
                break

        return previous_answers

    def _synthesize_answers(self, root, nodes):
        """
        Synthesize answers for non-leaf nodes from their children.
        Bottom-up traversal.
        """
        def synthesize_node(node):
            """Recursively synthesize answer from children."""
            if node.is_leaf:
                # Leaf node already has an answer
                return

            # First, ensure all children have answers
            for child in node.children:
                synthesize_node(child)

            # Collect child answers
            child_context = "\n".join([
                f"Q: {child.query}\nA: {child.answer}"
                for child in node.children
                if child.answer
            ])

            if not child_context:
                node.answer = "Unable to answer - no child answers available"
                node.reasoning = "Synthesis failed"
                return

            # Synthesize answer from children
            synthesis_prompt = f"""Based on the following context, use the fewest words possible to answer the original question.
Only give me the answer and do not output any other words.

Parent question: {node.query}

Sub-question answers:
{child_context}

Return your response in JSON format:
{{
    "answer": "the direct answer only (fewest words possible)",
    "reasoning": "how you combined the sub-answers"
}}

Response:"""

            response = self.llm.generate(synthesis_prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

            # Parse response
            try:
                import re
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                    node.answer = result.get('answer', response.strip())
                    node.reasoning = result.get('reasoning', 'Synthesized from children')
                else:
                    node.answer = response.strip()
                    node.reasoning = 'Synthesized from children'
            except:
                node.answer = response.strip() if response else "Unable to synthesize"
                node.reasoning = 'Synthesis attempted'

            print(f"{'  ' * node.depth}[Synthesized] {node.query[:80]}... → {node.answer[:100]}...")

        # Synthesize for root's children first
        for child in root.children:
            synthesize_node(child)

    def _generate_final_answer(self, question, root, nodes):
        """Generate final answer from the root node's children."""
        # Collect all root-level child answers
        final_context = "\n".join([
            f"Q: {child.query}\nA: {child.answer} (from {child.cited_from if child.is_leaf else 'synthesis'})"
            for child in root.children
            if child.answer
        ])

        if not final_context:
            return "Unable to answer the question.", "No answers available"

        final_prompt = f"""Based on the following context, use the fewest words possible to answer the original question.
Only give me the answer and do not output any other words.

Original question: {question}

Context:
{final_context}

Return your response in this JSON format:
{{
    "final_answer": "the direct answer only (fewest words possible)",
    "reasoning": "your thinking process and how you arrived at this answer"
}}

Response:"""

        response = self.llm.generate(final_prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

        # Parse response
        if not response:
            final_answer = root.children[-1].answer if root.children else "Unable to answer"
            final_reasoning = "No reasoning provided"
        else:
            try:
                import re
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                    final_answer = result.get('final_answer', '').strip()
                    final_reasoning = result.get('reasoning', '').strip()
                else:
                    final_answer = response.strip()
                    final_reasoning = "No reasoning provided"
            except:
                final_answer = response.strip()
                final_reasoning = "Failed to parse reasoning"

        if not final_answer:
            final_answer = root.children[-1].answer if root.children else "Unable to answer"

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
            answer_preview = (node['answer'][:60] + '...') if node['answer'] and len(node['answer']) > 60 else node['answer']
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
                label = node['original_query'][:40] + '...' if len(node['original_query']) > 40 else node['original_query']
            else:
                label = node['query'][:40] + '...' if len(node['query']) > 40 else node['query']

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

    def generate_multidoc_answer(self, query, context_docs, previous_answers=None):
        """
        Generate answer that can cite from MULTIPLE documents.

        Args:
            query: The sub-question to answer
            context_docs: List of retrieved documents
            previous_answers: List of previous Q&A pairs for context

        Returns:
            dict with keys:
                - answer: The answer text
                - cited_from: List of document IDs used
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

        prompt = f"""Answer the question based on the context below. You can cite information from MULTIPLE documents if needed.

Context:
{context}{previous_context}

Current sub-query: {query}

TASK:
Answer the sub-query using the given context. You can combine information from multiple documents.
Provide your reasoning for how you found the answer.

Return your response in this JSON format:
{{
    "answer": "your answer here or 'Not enough information'",
    "reasoning": "your thinking process: which documents you used, how you combined the information",
    "cited_from": ["doc_id_1", "doc_id_2", ...],  // List of ALL document IDs used
    "has_info": true or false
}}

Response:"""

        response = self.llm.generate(prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

        # Handle None or empty response
        if not response:
            print("Warning: Empty response from LLM for multidoc answer generation")
            return {
                "answer": "Unable to generate answer",
                "cited_from": [],
                "reasoning": "No response from LLM",
                "has_info": False
            }

        # Try to parse JSON response
        try:
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
            else:
                # Fallback to simple parsing
                result = {
                    "answer": response.strip(),
                    "cited_from": [doc['id'] for doc in context_docs][:2],  # Use first 2 docs as fallback
                    "reasoning": "Failed to parse JSON - used fallback",
                    "has_info": "not enough information" not in response.lower()
                }

            # Validate and fix cited_from to be a list
            if 'cited_from' not in result or not result['cited_from']:
                result['cited_from'] = []
            elif isinstance(result['cited_from'], str):
                # If it's a single string, convert to list
                result['cited_from'] = [result['cited_from']]

            # Ensure other required keys
            if 'reasoning' not in result:
                result['reasoning'] = "No reasoning provided"
            if 'has_info' not in result:
                result['has_info'] = "not enough information" not in result.get('answer', '').lower()
            if 'answer' not in result:
                result['answer'] = "Unable to generate answer"

            return result

        except json.JSONDecodeError as e:
            print(f"Warning: Failed to parse JSON response: {e}")
            # Fallback response
            return {
                "answer": response.strip(),
                "reasoning": "Failed to parse JSON",
                "cited_from": [doc['id'] for doc in context_docs][:2],
                "has_info": "not enough information" not in response.lower()
            }

    def simple_decompose_answer(self, question, max_retries=2):
        """
        Simple RAG with single decomposition - no graph, no further decomposition.
        Each sub-query can cite from MULTIPLE documents.

        Flow:
        1. Decompose question once at the beginning
        2. Answer each sub-query sequentially (can use multiple documents)
        3. Resolve placeholders using previous answers
        4. Synthesize final answer

        Args:
            question: The question to answer
            max_retries: Maximum number of retrieval retries per sub-query

        Returns:
            tuple: (final_answer, reasoning_steps, final_reasoning, initial_decomposition)
        """
        print(f"\n{'='*80}")
        print("SIMPLE DECOMPOSE & ANSWER (Multi-Doc Citation)")
        print(f"{'='*80}\n")
        print(f"Question: {question}\n")

        # Step 1: Decompose question ONCE
        print("--- DECOMPOSING QUESTION ---")
        sub_queries = self.decompose_question(question)
        print(f"Decomposed into {len(sub_queries)} sub-queries:")
        for i, sq in enumerate(sub_queries, 1):
            print(f"  {i}. {sq}")
        print()

        # Step 2: Answer each sub-query sequentially
        reasoning_steps = []

        for idx, sub_query in enumerate(sub_queries):
            print(f"--- SUB-QUERY {idx+1}/{len(sub_queries)} ---")
            print(f"Query: {sub_query}")

            # Resolve placeholders using previous answers
            resolved_query = sub_query
            dependencies = {}

            placeholders = self._extract_placeholders(sub_query)
            if placeholders:
                print(f"Found placeholders: {placeholders}")

                # Build context from previous answers
                context_for_placeholder = []
                for prev_step in reasoning_steps:
                    context_for_placeholder.append({
                        'query': prev_step['query'],
                        'answer': prev_step['answer']
                    })

                if context_for_placeholder:
                    # Use LLM to resolve placeholders
                    context_text = "\n".join([
                        f"Q: {item['query']}\nA: {item['answer']}"
                        for item in context_for_placeholder
                    ])

                    rewrite_prompt = f"""Rewrite the following question by replacing bracketed placeholders with actual information from the context.

Context:
{context_text}

Question with placeholders: {sub_query}

Output ONLY the rewritten question, nothing else.

Rewritten question:"""

                    resolved = self.llm.generate(rewrite_prompt, max_tokens=200, temperature=0.1)
                    if resolved and resolved.strip():
                        resolved_query = resolved.strip()
                        print(f"Resolved to: {resolved_query}")

                        # Track dependencies
                        for i, prev in enumerate(reasoning_steps):
                            if prev['answer'].lower() in resolved_query.lower():
                                dependencies[f"step_{i+1}"] = prev['query']

            # Retrieve documents
            print(f"Retrieving documents...")
            retrieved_docs = self.retrieve(resolved_query, top_k=self.top_k)
            print(f"Retrieved {len(retrieved_docs)} documents")

            # Try to answer (with retries)
            attempt = 0
            result = None

            while attempt <= max_retries:
                result = self.generate_multidoc_answer(
                    resolved_query,
                    retrieved_docs,
                    previous_answers=[{'query': step['query'], 'answer': step['answer']}
                                    for step in reasoning_steps]
                )

                if result['has_info'] and "not enough information" not in result['answer'].lower():
                    break

                if attempt < max_retries:
                    print(f"  ⚠ Not enough info. Retry {attempt+1}/{max_retries}...")
                    retrieved_docs = self.retrieve(resolved_query, top_k=self.top_k + 2)
                    attempt += 1
                else:
                    print(f"  ⚠ Max retries reached.")
                    break

            print(f"Answer: {result['answer']}")
            print(f"Cited from: {result['cited_from']}")
            print(f"Retrieved doc IDs: {[doc['id'] for doc in retrieved_docs]}")
            print()

            # Store reasoning step
            reasoning_steps.append({
                'query': sub_query,
                'resolved_query': resolved_query if resolved_query != sub_query else None,
                'dependencies': dependencies,
                'answer': result['answer'],
                'reasoning': result['reasoning'],
                'cited_from': result['cited_from'],  # List of doc IDs
                'retrieved_doc_ids': [doc['id'] for doc in retrieved_docs],
                'num_retrieved_docs': len(retrieved_docs),
                'has_info': result['has_info']
            })

        # Step 3: Generate final answer from all sub-answers
        print("--- GENERATING FINAL ANSWER ---")

        if not reasoning_steps:
            return "Unable to answer the question.", [], "No reasoning steps completed", sub_queries

        final_context = "\n".join([
            f"Q{i+1}: {step['query']}\nA{i+1}: {step['answer']} (from: {', '.join(step['cited_from']) if step['cited_from'] else 'none'})"
            for i, step in enumerate(reasoning_steps)
        ])

        final_prompt = f"""Based on the reasoning below, provide a comprehensive final answer to the original question.

Original question: {question}

Reasoning:
{final_context}

Return your response in JSON format:
{{
    "final_answer": "the direct answer to the original question",
    "reasoning": "how you synthesized the information from the sub-answers"
}}

Response:"""

        final_response = self.llm.generate(final_prompt, max_tokens=self.max_tokens, temperature=self.answer_temp)

        # Parse final answer
        final_answer = ""
        final_reasoning = ""

        if final_response:
            try:
                import re
                json_match = re.search(r'\{.*\}', final_response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                    final_answer = result.get('final_answer', '').strip()
                    final_reasoning = result.get('reasoning', '').strip()
                else:
                    final_answer = final_response.strip()
                    final_reasoning = "Failed to parse reasoning"
            except:
                final_answer = final_response.strip()
                final_reasoning = "Failed to parse JSON"

        if not final_answer:
            final_answer = reasoning_steps[-1]['answer'] if reasoning_steps else "Unable to answer"
            final_reasoning = "Used last sub-answer as fallback"

        print(f"Final Answer: {final_answer}")
        print(f"Reasoning: {final_reasoning}\n")

        return final_answer, reasoning_steps, final_reasoning, sub_queries
