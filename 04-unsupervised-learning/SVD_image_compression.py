# image compression using SVD (singular value decomposition)
# idea: a grayscale image is just a matrix of numbers.
# svd splits this matrix into layers, sorted from most important to least important.
# if we keep only the first k layers, we store much fewer numbers
# and we get back an image that is a bit blurry but still recognisable.
# no labels are used anywhere, so this is unsupervised learning.

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_sample_image

# load a sample photo and make it grayscale (average of red, green, blue)
photo = load_sample_image("china.jpg") / 255.0
img = photo.mean(axis=2)
rows, cols = img.shape
print("Image size:", rows, "x", cols, "=", rows * cols, "numbers")

# subtract the average of every column first
# otherwise the overall brightness takes most of the importance and fools the numbers
col_mean = img.mean(axis=0)
centered = img - col_mean

# svd: centered = U * S * Vt, S holds the importance of each layer
U, S, Vt = np.linalg.svd(centered, full_matrices=False)

def rebuild(k):
    # build the image again using only the top k layers
    return (U[:, :k] * S[:k]) @ Vt[:k] + col_mean

# how much of the variation in the image is kept by the top k layers
kept = np.cumsum(S ** 2) / np.sum(S ** 2)

print()
print(f"{'k':>4s} {'Numbers stored':>15s} {'Smaller by':>11s} {'Detail kept':>12s} {'PSNR (dB)':>10s}")
for k in [5, 20, 50, 100]:
    stored = k * (rows + cols + 1) + cols
    mse = np.mean((img - rebuild(k)) ** 2)
    psnr = 10 * np.log10(1 / mse)
    print(f"{k:4d} {stored:15d} {rows * cols / stored:10.1f}x {kept[k - 1] * 100:11.1f}% {psnr:10.1f}")

# smallest k that keeps 90 percent of the detail
k90 = int(np.argmax(kept >= 0.90)) + 1
print()
print("Layers needed to keep 90% of the detail:", k90, "out of", len(S))

# show the original, the compressed versions and the importance of the layers
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
axes[0, 0].imshow(img, cmap="gray")
axes[0, 0].set_title("Original")
for ax, k in zip([axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]], [5, 20, 50, 100]):
    ax.imshow(rebuild(k), cmap="gray")
    ax.set_title(f"Top {k} layers")
axes[1, 2].semilogy(S)
axes[1, 2].set_title("Importance of each layer")
axes[1, 2].set_xlabel("Layer number")
for ax in axes.ravel()[:5]:
    ax.axis("off")
plt.tight_layout()
plt.show()

print()
print("Summary:")
print(f"{k90} of {len(S)} layers keep 90% of the detail, so the first layers matter most.")
print("Small k gives a small file but a blurry image, big k gives a sharper image but a bigger file.")
print("So k is a trade-off between size and quality.")
print("The same idea is used in recommender systems, noise removal and text search.")
