import pandas as pd
file_path = "data/raw/fake_job_postings.csv"
df = pd.read_csv(file_path)
print("✅ Dataset successfully loaded!")
print(df.head())
print("\nTotal rows:", len(df))
