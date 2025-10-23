import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import warnings
import json
from FlagEmbedding import BGEM3FlagModel

model = BGEM3FlagModel('BAAI/bge-m3',  
                       use_fp16=True) 
warnings.filterwarnings("ignore")

# --- 1. MODEL LOADING ---
# We load all models here to avoid reloading them. For a real application,
# these would be part of a larger service.

print("Loading models... This may take a few minutes.")

# For generating the hops (Synthesizer)
generator_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
generator_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

# For P_rel (Retrieval Relevance) - a Cross-Encoder
# relevance_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
relevance_model = BGEM3FlagModel('BAAI/bge-m3',  use_fp16=True) 
# For P_entail (Grounded Entailment) - an NLI Model
nli_tokenizer = AutoTokenizer.from_pretrained('MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli')
nli_model = pipeline('text-classification', model='MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli', tokenizer=nli_tokenizer)

# For Faithfulness_Impact (Semantic Similarity)
similarity_model = SentenceTransformer('all-MiniLM-L6-v2')

print("Models loaded successfully.")

# --- 2. SIMULATED RAG SYSTEM ---

# A simple key-value store for our documents
DOC_STORE = {
    "doc1": "CD Projekt is a Polish video game developer, publisher and distributor based in Warsaw, founded in May 1994. The company is best known for developing and publishing The Witcher series of games and the futuristic open-world role-playing game Cyberpunk 2077.",
    "doc2": "As of December 2023, the joint CEO leadership of CD Projekt consists of Adam Kiciński and Michał Nowakowski. Adam Badowski serves as the company's Chief Strategy Officer.",
    "doc3": "The Witcher 3: Wild Hunt, an action role-playing game, was released in 2015 to critical acclaim, winning numerous Game of the Year awards."
}

# A placebo document for the faithfulness check
PLACEBO_DOC = "Cyberpunk 2077 is a sprawling open-world RPG known for its stunning, neon-drenched setting in Night City. Players take on the role of V, a mercenary outlaw, and navigate a world of corporate espionage and body modification."


def simple_retriever(query):
    """A very basic keyword-based retriever for demonstration."""
    best_doc_id = None
    max_score = -1
    for doc_id, text in DOC_STORE.items():
        score = sum(1 for word in query.lower().split() if word in text.lower())
        if score > max_score:
            max_score = score
            best_doc_id = doc_id
    return best_doc_id, DOC_STORE[best_doc_id]

def generate_hop(query, document_text):
    """Generates a synthesized hop based on a query and a document."""
    prompt = f"""
    Based on the following context, answer the question concisely.
    Context: "{document_text}"
    Question: "{query}"
    Answer:
    """
    inputs = generator_tokenizer(prompt, return_tensors="pt")
    outputs = generator_model.generate(**inputs, max_length=50)
    answer = generator_tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer

# --- 3. GCT METRIC IMPLEMENTATION ---

def calculate_relevance(query, document):
    """Pillar 1: Calculates retrieval relevance using a Cross-Encoder."""
    score = relevance_model.compute_score([[query, document]])
    return score['colbert'][0]

def calculate_entailment(premise, hypothesis):
    """Pillar 2: Calculates grounded entailment using an NLI model."""
    results = nli_model({"text": premise, "text_pair": hypothesis})
    # Find the score for the 'entailment' label
    
    # for result in results:
    #     print(result)
    #     result = json.loads(result)
    if results['label'] == 'entailment':
        return results['score']
    return 0.0

def calculate_faithfulness_impact(query, original_doc, original_hop, placebo_doc):
    """Pillar 3: Calculates causal impact via a counterfactual test."""
    # Generate a hop with the placebo document
    placebo_hop = generate_hop(query, placebo_doc)
    
    # Embed both original and placebo hops
    original_embedding = similarity_model.encode([original_hop])
    placebo_embedding = similarity_model.encode([placebo_hop])
    
    # Calculate similarity
    sim = cosine_similarity(original_embedding, placebo_embedding)[0][0]
    
    # Impact is 1 - similarity. High impact means the hop changed a lot.
    return 1 - sim


# --- 4. MAIN EXECUTION BLOCK ---

if __name__ == "__main__":
    initial_query = "Who is the CEO of the company that made Cyberpunk 2077?"
    print(f"--- Starting Multi-Hop RAG for query: '{initial_query}' ---\n")
    
    explanation_chain = []

    # --- HOP 1: Identify the developer ---
    print("--- HOP 1 ---")
    query1 = "What company made Cyberpunk 2077?"
    doc1_id, doc1_text = simple_retriever(query1)
    hop1 = generate_hop(query1, doc1_text)
    
    explanation_chain.append({
        "query": query1,
        "doc_id": doc1_id,
        "document": doc1_text,
        "hop": hop1
    })
    print(f"Query 1: {query1}")
    print(f"Retrieved Document 1 ({doc1_id}): '{doc1_text}'")
    print(f"Synthesized Hop 1: '{hop1}'\n")

    # --- HOP 2: Identify the CEO ---
    print("--- HOP 2 ---")
    # This step is simplified; a real system would parse hop1 to form the query.
    query2 = "Who is the CEO of CD Projekt?"
    doc2_id, doc2_text = simple_retriever(query2)
    hop2 = generate_hop(query2, doc2_text)
    
    explanation_chain.append({
        "query": query2,
        "doc_id": doc2_id,
        "document": doc2_text,
        "hop": hop2
    })
    print(f"Query 2: {query2}")
    print(f"Retrieved Document 2 ({doc2_id}): '{doc2_text}'")
    print(f"Synthesized Hop 2: '{hop2}'\n")
    
    # --- GCT EVALUATION ---
    print("--- Starting GCT Evaluation ---\n")
    
    link_scores = []
    
    for i, step in enumerate(explanation_chain):
        hop_num = i + 1
        print(f"--- Evaluating Hop {hop_num} ---")
        
        # 1. Calculate P_rel
        p_rel = calculate_relevance(step['query'], step['document'])
        print(f"P_rel (Relevance): {p_rel}")

        # 2. Calculate P_entail
        p_entail = calculate_entailment(step['document'], step['hop'])
        print(f"P_entail (Entailment): {p_entail}")

        # 3. Calculate Faithfulness Impact
        faithfulness_impact = calculate_faithfulness_impact(
            step['query'], step['document'], step['hop'], PLACEBO_DOC
        )
        print(f"Faithfulness Impact: {faithfulness_impact:.4f}")
        
        # Calculate the final score for this link
        score_link = p_rel * p_entail * faithfulness_impact
        link_scores.append(score_link)
        print(f"--> GCT Link Score for Hop {hop_num}: {score_link:.4f}\n")
        
    # Final GCT score is the geometric mean of the link scores
    if link_scores:
        final_gct_score = np.power(np.prod(link_scores), 1.0/len(link_scores))
    else:
        final_gct_score = 0.0
        
    print("--- FINAL RESULT ---")
    print(f"Final Grounded Causal Tracing (GCT) Score: {final_gct_score:.4f}")