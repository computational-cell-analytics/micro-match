import numpy as np, matplotlib.pyplot as plt

labels = ['A','B','C']
y1 = [3,5,2]
y2 = [4,2,6]

x = np.arange(len(labels))
w = 0.6                     # bar width
gap = 0.5 * w               # centre‑to‑centre distance (50 % overlap)

plt.bar(x - gap/2, y1, w, label='1', color='C0')
plt.bar(x + gap/2, y2, w, label='2', color='C1')
plt.xticks(x, labels)
plt.legend()
plt.show()
