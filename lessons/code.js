/* Code snippets shown in the "Code" card of each lesson. Every snippet is runnable Python. */
const SK = 'scikit-learn', NP = 'From scratch (NumPy)', PT = 'PyTorch';
const CODE = {
  'what-is-ml': [{ t: SK, c: `# ML recipe: learn the rules from data (+ answers)
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans

X, y = make_blobs(n_samples=200, centers=2, random_state=0)

# Supervised: we have the answers y
clf = LogisticRegression().fit(X, y)
print("prediction for (0, 0):", clf.predict([[0, 0]]))

# Unsupervised: same data, but we ignore y
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
print("cluster of first point:", km.labels_[0])` }],

  'data-features': [{ t: SK, c: `import pandas as pd
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df = iris.frame                    # a table: rows = samples, columns = features
X = df.drop(columns="target")      # features (inputs)
y = df["target"]                   # label (what we predict)
print(X.shape, y.unique())

# one-hot encode a categorical column
species = pd.Series(["setosa", "versicolor", "setosa"])
print(pd.get_dummies(species))` }],

  'overfitting': [{ t: SK, c: `import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (30, 1))
y = 0.55 * np.sin(2.4 * X[:, 0]) + rng.normal(0, 0.13, 30)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

for degree in [1, 4, 11]:
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression()).fit(X_tr, y_tr)
    train_err = mean_squared_error(y_tr, model.predict(X_tr))
    test_err = mean_squared_error(y_te, model.predict(X_te))
    print(f"degree {degree:2d}  train={train_err:.4f}  test={test_err:.4f}")` }],

  'bias-variance': [{ t: NP, c: `import numpy as np

rng = np.random.default_rng(0)
f = lambda x: 0.55 * np.sin(2.4 * x)          # the true curve
xs = np.linspace(-1, 1, 41)

def fit_once(degree):
    x = rng.uniform(-1, 1, 20)                # a fresh noisy dataset
    y = f(x) + rng.normal(0, 0.2, 20)
    return np.polyval(np.polyfit(x, y, degree), xs)

for degree in [1, 3, 9]:
    fits = np.array([fit_once(degree) for _ in range(200)])
    bias2 = np.mean((fits.mean(axis=0) - f(xs)) ** 2)   # average fit vs truth
    variance = np.mean(fits.var(axis=0))                # spread of the fits
    print(f"degree {degree}: bias^2={bias2:.4f}  variance={variance:.4f}")` }],

  'linreg': [{ t: SK, c: `import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (50, 1))
y = 0.6 * X[:, 0] + 0.15 + rng.normal(0, 0.1, 50)

model = LinearRegression().fit(X, y)
print(model.coef_, model.intercept_)     # close to 0.6 and 0.15
print(model.predict([[0.5]]))` },
  { t: NP, c: `import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, 50)
y = 0.6 * x + 0.15 + rng.normal(0, 0.1, 50)

w, b, lr = -0.9, 0.75, 0.15             # bad starting guess
for i in range(200):
    pred = w * x + b
    loss = np.mean((pred - y) ** 2)      # MSE
    dw = 2 * np.mean((pred - y) * x)     # gradient w.r.t. w
    db = 2 * np.mean(pred - y)           # gradient w.r.t. b
    w -= lr * dw                         # step downhill
    b -= lr * db
    if i % 40 == 0:
        print(i, round(loss, 4), round(w, 3), round(b, 3))` }],

  'logreg': [{ t: SK, c: `from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression

X, y = make_blobs(n_samples=200, centers=2, cluster_std=1.5, random_state=1)
clf = LogisticRegression().fit(X, y)
print("accuracy:", clf.score(X, y))
print("P(class=1) at (0, 0):", clf.predict_proba([[0, 0]])[0, 1])
print("w, b:", clf.coef_, clf.intercept_)` },
  { t: NP, c: `import numpy as np

sigmoid = lambda z: 1 / (1 + np.exp(-z))

def train(X, y, lr=0.5, steps=500):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = sigmoid(X @ w + b)                 # probabilities
        w -= lr * X.T @ (p - y) / len(y)       # gradient of log loss
        b -= lr * np.mean(p - y)
    return w, b

# loss = -mean(y*log(p) + (1-y)*log(1-p))` }],

  'regularization': [{ t: SK, c: `import numpy as np
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (30, 1))
y = 0.55 * np.sin(2.4 * X[:, 0]) + rng.normal(0, 0.14, 30)

models = [("none", LinearRegression()),
          ("ridge", Ridge(alpha=0.01)),
          ("lasso", Lasso(alpha=0.001, max_iter=100000))]
for name, reg in models:
    m = make_pipeline(PolynomialFeatures(10, include_bias=False), reg).fit(X, y)
    w = m[-1].coef_
    print(f"{name:5s} max|w|={abs(w).max():8.2f}  zero weights={(abs(w) < 1e-8).sum()}")` }],

  'scaling': [{ t: SK, c: `from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_wine

X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)

raw = KNeighborsClassifier().fit(X_tr, y_tr).score(X_te, y_te)
# the pipeline fits the scaler on TRAIN data only, then reuses it on test data
scaled = make_pipeline(StandardScaler(), KNeighborsClassifier()).fit(X_tr, y_tr).score(X_te, y_te)
print("raw:", round(raw, 3), "scaled:", round(scaled, 3))` }],

  'optimizers': [{ t: NP, c: `import numpy as np

grad = lambda p: np.array([p[0], 12 * p[1]])        # loss = 0.5*(x^2 + 12*y^2)

def run(step, n=100):
    p, state = np.array([-1.7, 0.85]), {}
    for t in range(1, n + 1):
        p = step(p, grad(p), state, t)
    return p

sgd = lambda p, g, s, t: p - 0.05 * g

def momentum(p, g, s, t, beta=0.9):
    s["v"] = beta * s.get("v", 0) + g
    return p - 0.05 * s["v"]

def adam(p, g, s, t, b1=0.9, b2=0.999):
    s["m"] = b1 * s.get("m", 0) + (1 - b1) * g
    s["v"] = b2 * s.get("v", 0) + (1 - b2) * g * g
    m_hat, v_hat = s["m"] / (1 - b1 ** t), s["v"] / (1 - b2 ** t)
    return p - 0.1 * m_hat / (np.sqrt(v_hat) + 1e-8)

for name, f in [("SGD", sgd), ("Momentum", momentum), ("Adam", adam)]:
    print(name, run(f))` },
  { t: PT, c: `import torch

w = torch.tensor([-1.7, 0.85], requires_grad=True)
opt = torch.optim.Adam([w], lr=0.1)        # try SGD([w], lr=0.05, momentum=0.9)
for _ in range(100):
    loss = 0.5 * (w[0] ** 2 + 12 * w[1] ** 2)
    opt.zero_grad()
    loss.backward()                        # gradients via autograd
    opt.step()                             # the optimiser update rule
print(w.detach())` }],

  'knn': [{ t: SK, c: `from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

X, y = make_blobs(n_samples=200, centers=2, cluster_std=2.0, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)

for k in [1, 5, 15]:
    knn = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)
    print("k =", k, "test accuracy =", knn.score(X_te, y_te))` },
  { t: NP, c: `import numpy as np
from collections import Counter

def knn_predict(X_train, y_train, q, k=5):
    d = np.linalg.norm(X_train - q, axis=1)          # distance to every stored point
    nearest = np.argsort(d)[:k]                      # indices of the k closest
    return Counter(y_train[nearest]).most_common(1)[0][0]   # majority vote` }],

  'naive-bayes': [{ t: SK, c: `from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
nb = GaussianNB().fit(X, y)
print(nb.class_prior_)              # priors P(class)
print(nb.predict_proba(X[:1]))      # posterior P(class | x)` },
  { t: NP, c: `import numpy as np

def pdf(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))

def fit(x, y):                      # per class: mean, std, prior
    return {c: (x[y == c].mean(), x[y == c].std(), np.mean(y == c)) for c in np.unique(y)}

def posterior(params, x):
    score = {c: prior * pdf(x, m, s) for c, (m, s, prior) in params.items()}   # prior * likelihood
    Z = sum(score.values())
    return {c: v / Z for c, v in score.items()}                               # normalise` }],

  'decision-tree': [{ t: SK, c: `from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.datasets import make_moons

X, y = make_moons(200, noise=0.25, random_state=0)
for depth in [2, 4, None]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y)
    print("max_depth =", depth, "train accuracy =", tree.score(X, y))

print(export_text(DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)))` },
  { t: NP, c: `import numpy as np

def gini(y):
    if len(y) == 0:
        return 0.0
    p = np.mean(y == 1)
    return 2 * p * (1 - p)

def best_split(X, y):
    best = (None, None, 1.0)                       # (feature, threshold, impurity)
    for f in range(X.shape[1]):
        for t in np.unique(X[:, f]):
            left, right = y[X[:, f] <= t], y[X[:, f] > t]
            score = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
            if score < best[2]:
                best = (f, t, score)
    return best` }],

  'svm': [{ t: SK, c: `from sklearn.svm import SVC
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=100, centers=2, cluster_std=1.0, random_state=6)
svm = SVC(kernel="linear", C=1.0).fit(X, y)
print("support vectors:", len(svm.support_vectors_))
print("w =", svm.coef_, " b =", svm.intercept_)
# kernel="rbf" gives curved decision boundaries` },
  { t: NP + ' (perceptron)', c: `import numpy as np

def perceptron(X, y, lr=0.1, epochs=100):          # labels y in {-1, +1}
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        mistakes = 0
        for xi, yi in zip(X, y):
            if yi * (xi @ w + b) <= 0:             # misclassified
                w += lr * yi * xi
                b += lr * yi
                mistakes += 1
        if mistakes == 0:
            break
    return w, b` }],

  'random-forest': [{ t: SK, c: `from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(400, noise=0.3, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)

tree = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
forest = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_tr, y_tr)
print("single tree:", tree.score(X_te, y_te), " forest:", forest.score(X_te, y_te))` },
  { t: NP + ' (bagging)', c: `import numpy as np
from sklearn.tree import DecisionTreeClassifier

def bagging(X, y, n_trees=25, seed=0):
    rng = np.random.default_rng(seed)
    trees = []
    for _ in range(n_trees):
        idx = rng.integers(0, len(X), len(X))           # bootstrap: rows with replacement
        trees.append(DecisionTreeClassifier().fit(X[idx], y[idx]))
    return trees

def vote(trees, X):
    return (np.mean([t.predict(X) for t in trees], axis=0) > 0.5).astype(int)` }],

  'gradient-boosting': [{ t: SK, c: `import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (200, 1))
y = 0.6 * np.sin(3 * X[:, 0]) + rng.normal(0, 0.14, 200)

gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=1)  # depth 1 = stumps
gb.fit(X, y)
print("R^2:", gb.score(X, y))` },
  { t: NP + ' + stumps', c: `import numpy as np
from sklearn.tree import DecisionTreeRegressor

def boost(X, y, rounds=50, lr=0.3):
    F = np.full(len(y), y.mean())              # start from the mean
    stumps = []
    for _ in range(rounds):
        residual = y - F                       # what is still wrong
        h = DecisionTreeRegressor(max_depth=1).fit(X, residual)
        F += lr * h.predict(X)                 # add a small correction
        stumps.append(h)
    return y.mean(), stumps` }],

  'kmeans': [{ t: SK, c: `from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=300, centers=3, random_state=0)

# elbow method: inertia for K = 1..8
inertias = [KMeans(k, n_init=10, random_state=0).fit(X).inertia_ for k in range(1, 9)]
print([round(v) for v in inertias])

km = KMeans(3, n_init=10, random_state=0).fit(X)
print(km.cluster_centers_)` },
  { t: NP, c: `import numpy as np

def kmeans(X, k, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]                       # random start
    for _ in range(iters):
        labels = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)   # assign step
        new = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j]
                        for j in range(k)])                                 # update step
        if np.allclose(new, C):
            break
        C = new
    return C, labels` }],

  'hierarchical': [{ t: SK + ' / SciPy', c: `from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

X, _ = make_blobs(n_samples=24, centers=3, cluster_std=0.6, random_state=0)

Z = linkage(X, method="average")        # also: "single", "complete"
dendrogram(Z)
plt.show()

labels = AgglomerativeClustering(n_clusters=3, linkage="average").fit_predict(X)
print(labels)` }],

  'dbscan': [{ t: SK, c: `from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons

X, _ = make_moons(300, noise=0.06, random_state=0)
db = DBSCAN(eps=0.14, min_samples=4).fit(X)

n_clusters = len(set(db.labels_) - {-1})        # label -1 means noise
print("clusters:", n_clusters, " noise points:", (db.labels_ == -1).sum())` }],

  'pca': [{ t: SK, c: `from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris

X, _ = load_iris(return_X_y=True)
Xs = StandardScaler().fit_transform(X)
pca = PCA(n_components=2).fit(Xs)
print(pca.explained_variance_ratio_)     # share of variance kept by PC1, PC2
Z = pca.transform(Xs)                    # 4-D data -> 2-D` },
  { t: NP, c: `import numpy as np

def pca(X, k):
    Xc = X - X.mean(0)                    # 1. centre the data
    C = np.cov(Xc, rowvar=False)          # 2. covariance matrix
    vals, vecs = np.linalg.eigh(C)        # 3. eigenvalues (ascending) and eigenvectors
    order = np.argsort(vals)[::-1]
    W = vecs[:, order[:k]]                # 4. top-k principal components
    return Xc @ W, vals[order] / vals.sum()   # projected data, explained-variance ratios` }],

  'label-spreading': [{ t: SK, c: `import numpy as np
from sklearn.semi_supervised import LabelSpreading
from sklearn.datasets import make_moons

X, y = make_moons(200, noise=0.06, random_state=0)
y_partial = np.full_like(y, -1)                          # -1 means "unlabelled"
for c in [0, 1]:
    y_partial[np.where(y == c)[0][0]] = c                # keep ONE label per class

model = LabelSpreading(kernel="knn", n_neighbors=7).fit(X, y_partial)
print("accuracy on all points:", (model.transduction_ == y).mean())` }],

  'self-training': [{ t: SK, c: `import numpy as np
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=160, centers=2, cluster_std=2.0, random_state=0)
y_partial = np.full_like(y, -1)
for c in [0, 1]:
    y_partial[np.where(y == c)[0][:3]] = c               # only 3 labels per class

model = SelfTrainingClassifier(LogisticRegression(), threshold=0.9).fit(X, y_partial)
print("accuracy:", model.score(X, y))` }],

  'neuron': [{ t: NP, c: `import numpy as np

relu = lambda z: np.maximum(0, z)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

x = np.array([0.3, 0.4])         # inputs
w = np.array([1.5, 1.0])         # weights
b = 0.0                          # bias

z = w @ x + b                    # weighted sum
print("z =", z)
print("sigmoid:", sigmoid(z), " tanh:", np.tanh(z), " relu:", relu(z))` }],

  'backprop': [{ t: NP, c: `import numpy as np

sigmoid = lambda z: 1 / (1 + np.exp(-z))
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])                       # XOR

rng = np.random.default_rng(3)
W1, b1 = rng.normal(0, 1.5, (2, 2)), np.zeros((1, 2))
W2, b2 = rng.normal(0, 1.5, (2, 1)), np.zeros((1, 1))
lr = 1.2

for epoch in range(5000):
    h = sigmoid(X @ W1 + b1)                             # forward: hidden layer
    o = sigmoid(h @ W2 + b2)                             # forward: output
    loss = 0.5 * np.mean((o - y) ** 2)
    d_out = (o - y) * o * (1 - o)                        # backward: output error
    d_hid = (d_out @ W2.T) * h * (1 - h)                 # backward: hidden error (chain rule)
    W2 -= lr * h.T @ d_out;  b2 -= lr * d_out.sum(0, keepdims=True)     # update
    W1 -= lr * X.T @ d_hid;  b1 -= lr * d_hid.sum(0, keepdims=True)

print(o.round(2).ravel())        # should approach [0, 1, 1, 0]` },
  { t: PT, c: `import torch, torch.nn as nn

X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([[0.], [1.], [1.], [0.]])               # XOR

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1), nn.Sigmoid())
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for epoch in range(2000):
    loss = nn.functional.binary_cross_entropy(model(X), y)
    opt.zero_grad()
    loss.backward()               # autograd = backpropagation for you
    opt.step()
print(model(X).detach().round().squeeze())` }],

  'playground': [{ t: SK, c: `from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

X, y = make_circles(400, noise=0.08, factor=0.4, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)

print("no hidden layer:", LogisticRegression().fit(X_tr, y_tr).score(X_te, y_te))
for layers in [(4,), (8, 8)]:
    mlp = MLPClassifier(layers, activation="tanh", max_iter=2000, random_state=0).fit(X_tr, y_tr)
    print("hidden layers", layers, "->", mlp.score(X_te, y_te))` },
  { t: PT, c: `import torch, torch.nn as nn
from sklearn.datasets import make_circles

X, y = make_circles(400, noise=0.08, factor=0.4, random_state=0)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1))
opt = torch.optim.Adam(model.parameters(), lr=0.03)
loss_fn = nn.BCEWithLogitsLoss()
for epoch in range(300):
    loss = loss_fn(model(X), y)
    opt.zero_grad(); loss.backward(); opt.step()
print("accuracy:", ((model(X) > 0).float() == y).float().mean().item())` }],

  'convolution': [{ t: NP, c: `import numpy as np

def conv2d(img, kernel):
    kh, kw = kernel.shape
    out = np.zeros((img.shape[0] - kh + 1, img.shape[1] - kw + 1))
    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            out[r, c] = np.sum(img[r:r + kh, c:c + kw] * kernel)   # multiply & sum
    return out

vertical_edge = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
img = np.zeros((8, 8)); img[1:7, 1:7] = 1; img[3:5, 3:5] = 0       # square with a hole

fmap = np.maximum(0, conv2d(img, vertical_edge))      # convolution + ReLU  -> 6x6
pooled = fmap.reshape(3, 2, 3, 2).max(axis=(1, 3))    # 2x2 max-pool        -> 3x3
print(fmap); print(pooled)` },
  { t: PT, c: `import torch.nn as nn

# a small CNN for 28x28 grayscale images (e.g. MNIST digits)
cnn = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3),  nn.ReLU(), nn.MaxPool2d(2),    # 28 -> 26 -> 13
    nn.Conv2d(8, 16, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),    # 13 -> 11 -> 5
    nn.Flatten(),
    nn.Linear(16 * 5 * 5, 10),                                       # 10 digit classes
)` }],

  'confusion': [{ t: SK, c: `from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

y_true = [1, 1, 1, 0, 0, 0, 0, 1]
y_pred = [1, 0, 1, 0, 1, 0, 0, 1]

print(confusion_matrix(y_true, y_pred))        # [[TN, FP], [FN, TP]]
print("precision:", precision_score(y_true, y_pred))
print("recall:   ", recall_score(y_true, y_pred))
print("F1:       ", f1_score(y_true, y_pred))
# with probabilities: y_pred = (proba >= 0.7).astype(int)   # a stricter threshold` }],

  'roc': [{ t: SK, c: `from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(1000, n_features=5, class_sep=0.8, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)

scores = LogisticRegression().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
fpr, tpr, thresholds = roc_curve(y_te, scores)      # one point per threshold
print("AUC:", roc_auc_score(y_te, scores))` }],

  'cross-validation': [{ t: SK, c: `from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), KNeighborsClassifier(5))   # scaler is refit inside each fold
cv = StratifiedKFold(5, shuffle=True, random_state=0)

scores = cross_val_score(model, X, y, cv=cv)
print(scores.round(3), "mean =", scores.mean().round(3), "std =", scores.std().round(3))

# tune a hyperparameter with CV
grid = GridSearchCV(model, {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9, 15]}, cv=cv).fit(X, y)
print("best:", grid.best_params_)` }],

  'qlearning': [{ t: NP, c: `import numpy as np

rng = np.random.default_rng(0)
ROWS, COLS = 4, 6
goal, pit, walls = (0, 5), (1, 5), {(1, 1), (2, 1), (2, 3)}        # (row, col)
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]                          # up, right, down, left
Q = np.zeros((ROWS, COLS, 4))
alpha, gamma, eps = 0.5, 0.9, 0.3

def step(s, a):
    r, c = s[0] + moves[a][0], s[1] + moves[a][1]
    if not (0 <= r < ROWS and 0 <= c < COLS) or (r, c) in walls:
        r, c = s                                                    # bumped into a wall
    reward = 1 if (r, c) == goal else -1 if (r, c) == pit else -0.04
    return (r, c), reward, (r, c) in (goal, pit)

for episode in range(500):
    s, done = (3, 0), False
    while not done:
        a = rng.integers(4) if rng.random() < eps else int(np.argmax(Q[s]))    # epsilon-greedy
        s2, r, done = step(s, a)
        target = r + (0 if done else gamma * np.max(Q[s2]))                    # Bellman target
        Q[s][a] += alpha * (target - Q[s][a])                                  # Q-learning update
        s = s2

print(np.argmax(Q, axis=2))      # learned policy: 0=up 1=right 2=down 3=left` }]
};
