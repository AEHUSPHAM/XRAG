import pandas as pd

df = pd.read_csv("/Users/aehus/ATMRI/CAG/ablation_results_20251016_150734/analysis/document_impacts.csv")
print(df.head())

cnt = 0
for line in df.iterrows():
    if line[1]['answer_matches']:
        print(line)
        cnt+=1
print(cnt)
print(len(df))