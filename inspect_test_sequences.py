import pandas as pd

X_test = pd.read_csv("/Users/ayan/Programs/SNCF_project/data/x_test.csv")
print("--- X_TEST SAMPLE DATE & GARE ---")
sample_date = X_test['date'].iloc[0]
sample_gare = X_test['gare'].iloc[0]

sub = X_test[(X_test['date'] == sample_date) & (X_test['gare'] == sample_gare)].copy()
print(f"Date: {sample_date}, Gare: {sample_gare}, Count: {len(sub)}")
print(sub[['train', 'arret', 'p2q0', 'p3q0', 'p4q0', 'p0q2', 'p0q3', 'p0q4']].head(10))

print("\n--- X_TEST DATE DISTRIBUTION ---")
print(X_test['date'].value_counts().sort_index())
