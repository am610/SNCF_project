import pandas as pd

X_train = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/x_train.csv")
X_test = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/x_test.csv")

print("--- TRAIN CODE LENGTHS ---")
print("Train train code lengths:", X_train['train'].str.len().value_counts())
print("Test train code lengths:", X_test['train'].str.len().value_counts())

print("\n--- TRAIN PREFIX (FIRST 1, 2, 4 CHARS) OVERLAP ---")
for k in [1, 2, 3, 4]:
    tr_pref = set(X_train['train'].str[:k].unique())
    te_pref = set(X_test['train'].str[:k].unique())
    ov = te_pref.intersection(tr_pref)
    print(f"Prefix length {k}: Train unique={len(tr_pref)}, Test unique={len(te_pref)}, Overlap={len(ov)} ({len(ov)/len(te_pref)*100:.1f}%)")

print("\n--- SAMPLE TRAIN CODES ---")
print("Train sample:", X_train['train'].sample(10, random_state=42).tolist())
print("Test sample:", X_test['train'].sample(10, random_state=42).tolist())
