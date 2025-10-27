"""
Adaptive RAG - Prompt templates for question decomposition and answering.

This module contains all the prompt templates used by AdaptiveRAG.
"""


def get_placeholder_rewrite_prompt(context_section, query, placeholder_list):
    """
    Prompt for rewriting query by replacing placeholders with actual information.

    Args:
        context_section: Previous Q&A context
        query: Query with placeholders
        placeholder_list: Comma-separated list of placeholders

    Returns:
        str: The prompt
    """
    return f"""Rewrite the following question to be self-contained by replacing bracketed placeholders with the actual information from the previous context.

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


def get_synthesis_prompt(node_query, child_context):
    """
    Prompt for synthesizing answer from child nodes.

    Args:
        node_query: Parent question
        child_context: Q&A from children

    Returns:
        str: The prompt
    """
    return f"""Based on the following context, use the fewest words possible to answer the original question.
Only give me the answer and do not output any other words.

Parent question: {node_query}

Sub-question answers:
{child_context}

Return your response in JSON format:
{{
    "answer": "the direct answer only (fewest words possible)",
    "reasoning": "how you combined the sub-answers"
}}

Response:"""


def get_final_answer_prompt(question, final_context):
    """
    Prompt for generating final answer from root-level children.

    Args:
        question: Original question
        final_context: Combined Q&A context

    Returns:
        str: The prompt
    """
    return f"""Based on the following context, use the fewest words possible to answer the original question.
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

def get_single_doc_answer_prompt(context, query, previous_context=""):
    """
    Prompt for answering with STRICT single-document citation constraint.
    If multiple documents are needed, LLM must break down into smaller sub-queries.

    Args:
        context: Retrieved documents context
        query: Current sub-query
        previous_context: Previous Q&A pairs

    Returns:
        str: The prompt
    """
    return f"""Answer the question based on the context below. The answer should be a statement that can answer the question with the information from the context.

STRICT CONSTRAINTS:
- You MUST return every answer which is cited from EXACTLY 1 document only
- If the sub-query needs to cite multiple documents, you MUST break it into smaller sub-queries
- Each sub-query MUST be answerable from the information in 1 document only
- The return schema will have a list of sub_query, and each sub_query will have its 1 answer and 1 cited_from (the id of the document used to answer)
- If there is not enough information to answer the sub-query, please return "Not enough information"

Context:
{context}{previous_context}

Question: {query}

Return your response in this JSON format:
{{
    "needs_breakdown": true or false,  // true if this query needs multiple documents and should be broken down
    "sub_queries": ["sub-query 1", "sub-query 2", ...],  // only if needs_breakdown=true, list of smaller queries
    "answer": "your answer here or 'Not enough information'",  // only if needs_breakdown=false
    "reasoning": "your thinking process",
    "cited_from": "doc_id",  // only if needs_breakdown=false, exactly ONE document ID
    "has_info": true or false
}}

Response:"""


def get_replan_prompt(original_query, attempted_sub_queries, failed_attempts, retrieved_context):
    """
    Prompt for re-planning when stuck or insufficient information.

    Args:
        original_query: The original question
        attempted_sub_queries: List of sub-queries already tried
        failed_attempts: Details about what failed
        retrieved_context: Summary of what was retrieved

    Returns:
        str: The prompt
    """
    attempted_section = "\n".join([f"  - {sq}" for sq in attempted_sub_queries])
    failed_section = "\n".join([f"  - {fail}" for fail in failed_attempts])

    return f"""The current query decomposition plan is not working. You need to provide a NEW PLAN to answer the original question.

Original Question: {original_query}

Previous attempts (sub-queries that were tried):
{attempted_section}

Why they failed:
{failed_section}

Retrieved context summary:
{retrieved_context}

TASK:
Analyze why the previous plan failed and create a COMPLETELY NEW decomposition strategy.
- Consider different angles or aspects of the question
- Break down the question differently
- Think about what information is actually needed

Return your response in JSON format:
{{
    "analysis": "why the previous plan didn't work",
    "new_strategy": "explanation of the new approach",
    "sub_queries": ["new sub-query 1", "new sub-query 2", ...],  // the new decomposition plan
    "reasoning": "why this new plan should work better"
}}

Response:"""


def get_reasoning_steps_prompt(context, query, previous_context=""):
    """
    Prompt for answering with step-by-step reasoning where each step cites exactly 1 document.

    Args:
        context: Retrieved documents with IDs
        query: The sub-question to answer
        previous_context: Previous Q&A pairs for context

    Returns:
        str: The prompt
    """
    return f"""Answer the question by reasoning step-by-step. Each reasoning step MUST cite information from EXACTLY ONE document only.

CRITICAL REQUIREMENTS:
1. Break down your reasoning into clear, atomic steps
2. Each step should state ONE piece of information that helps answer the question
3. Each step MUST be inferred/cited from EXACTLY ONE document (cite by document ID)
4. If you CANNOT accurately provide step-by-step reasoning where each step is cited from exactly 1 document, set "can_answer" to FALSE
5. Only set "can_answer" to TRUE if you can provide accurate reasoning steps with single-document citations

Context (with document IDs):
{context}{previous_context}

Question: {query}

Return your response in JSON format:
{{
    "can_answer": true or false,  // TRUE only if you can accurately break down into single-doc citation steps
    "reasoning_steps": [
        {{
            "step": "A clear statement of one piece of information",
            "cited_from": "document_id"  // EXACTLY ONE document ID
        }},
        ...
    ],  // Only provide if can_answer=true
    "final_answer": "The concise final answer based on your reasoning steps",  // Only if can_answer=true
    "needs_replan": true or false,  // Set to true if retrieval attempts exhausted and still cannot answer
    "replan_reason": "Why you need replanning (only if needs_replan=true)"
}}

Response:"""
