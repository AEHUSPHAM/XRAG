from datasets import load_dataset
import json

# Load the MuSiQue dataset
ds = load_dataset("dgslibisey/MuSiQue")

# Save train split to JSON
with open('musique_train.json', 'w') as f:
    train_data = [example for example in ds['train']]
    json.dump(train_data, f, indent=2)
    print(f"Saved {len(train_data)} training examples to musique_train.json")

# Save test split to JSON
with open('musique_test.json', 'w') as f:
    test_data = [example for example in ds['validation']]
    json.dump(test_data, f, indent=2)
    print(f"Saved {len(test_data)} test examples to musique_test.json")