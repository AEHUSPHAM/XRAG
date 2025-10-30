python retrieval_replan.py --dataset musique --no_cache --no_sentence_rewriting --max_replan 3

# Example with limited samples for testing
# python retrieval_replan.py --dataset musique --no_cache --no_sentence_rewriting --num_samples 10 --max_replan 2

# Example with more replanning allowed
# python retrieval_replan.py --dataset musique --no_cache --no_sentence_rewriting --max_replan 5

python retrieval.py --dataset hotpotqa --no_cache --no_sentence_rewriting