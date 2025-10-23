counter = 0
previous_answer = ""
schema_1 = """{
    "sub_query": [],
    "answer" [],
    "cited_from": [],
}"""
prompt = f"""Answer the question based on the context below. The answer should be a statement that can answer the question with the information from the context.

Constrain:
- You must return every answer which cited from 1 document only
- If the sub-query need to cite in multiple documents, please break it into smaller sub-query and make sure each sub-query can be answer from the information of 1 sub-question
- The return schema will have a list of sub_query and each sub_query will have its 1 answer and 1 cite_from (the id of the document used to answer).
- If there is not information to answer the sub-query, please return "Not enough information"

Context:
{context}

Question: {query}

Answer:"""
while :
    sub_queries = decompose(query, reasoning_context)
    
    context = ""
    _index = 0
    sub_query = sub_queries[_index]

    relevant_document  = retrieveal(sub_query, embedding_store, top_k=3)
    previous_answer = answer
    answer = llm_invoke(prompt.format(query = sub_query, context = relevant_document))
    if "Not enough information" in answer["answer"]: 
        reasoning_context = You will provide new planning to answer {query} with predefine sub_queries: {sub_queries[:_id]}
        break

    

    sub_queries = sub_queries[:_index] + answer["sub_queries"] + sub_queries[_index+1:]

    if difference(previous_answer, answer):
        retrieval_counter += 1
        retrieval_context += "Sub_query: {sub_query}"
        retrieval_context += "Answer: {answer}"
    else:
        reasoning_context = You will provide new planning to answer {query} with predefine sub_queries: {sub_queries[:_id]}
        break

