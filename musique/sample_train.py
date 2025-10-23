import json
import random

# Load the full training data
with open('musique_train.json', 'r') as f:
    train_data = json.load(f)

# Randomly sample 100 examples
random.seed(42)
train_sample_100 = random.sample(train_data, 5)

# Save to new file
with open('musique_train_5.json', 'w') as f:
    json.dump(train_sample_100, f, indent=2)

print(f"Randomly sampled 100 examples from {len(train_data)} training examples")
print(f"Saved to musique_train_100.json")
