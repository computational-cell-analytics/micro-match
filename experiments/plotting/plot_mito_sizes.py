
import pandas as pd, seaborn as sns, matplotlib.pyplot as plt
df = pd.read_csv("mito_sizes.csv")
print(f"Number of mitochondria: {len(df)}, mean size: {df['size'].mean():.2f}, median size: {df['size'].median():.2f}")
print(f"Size range: {df['size'].min():.2f} - {df['size'].max():.2f}")
sns.histplot(df["size"], bins=250, kde=False)
plt.xlabel("Volume (µm³)"); plt.title("Mitochondria volume distribution")
plt.show()

sns.histplot(df["size"][df["size"] < 50000], bins=100, kde=False)
plt.xlabel("Volume"); plt.title("Mitochondria volume distribution")
plt.show()

sns.histplot(df["size"][df["size"] < 10000], bins=100, kde=False)
plt.xlabel("Volume"); plt.title("Mitochondria volume distribution")
plt.show()