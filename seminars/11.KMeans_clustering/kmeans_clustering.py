# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo>=0.23.3",
#     "matplotlib",
#     "numpy",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="AI - k-Means Clustering")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # k-Means Clustering (Unsupervised Learning)

    **Agenda**

    1. Unsupervised learning - learning without labels
    2. Clustering
    3. The k-means algorithm
    4. Does it always work? Local optima, random restarts, k-means++
    5. How many clusters?
    6. When k-means fails
    7. Variants of k-means
    8. Hierarchical clustering
    9. Comparison with other algorithms
    10. Pros and cons
    11. Summary
    12. Homework: k-means clustering
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup: imports and helper code

    The helpers generate the toy datasets, run k-means and the other clustering methods, and draw the figures. You do not
    need to understand the helper code.
    """)
    return


@app.cell
def _():
    # The imports used in the rest of the notebook
    import matplotlib.pyplot as plt
    import numpy as np

    return np, plt


@app.cell
def _(np, plt):
    # Helper code that can be skipped

    COLOURS = np.array(["#c62828", "#1f4e79", "#2e7d32", "#ef6c00", "#6a1b9a", "#00838f", "#ad1457", "#5d4037"])


    def make_blobs(centers, n, spread, rng):
        # n points around every centre, with the given spread (standard deviation)
        return np.vstack([rng.normal(center, spread, (n, 2)) for center in centers])


    def squared_distances(X, centroids):
        # the squared distance from every point to every centroid: shape (number of points, number of centroids)
        return ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)


    def run_kmeans(X, initial_centroids, max_iterations=100):
        # returns the history: (centroids, assignment, WCSS) at every iteration
        centroids, history = np.array(initial_centroids, dtype=float), []
        for _ in range(max_iterations):
            distances = squared_distances(X, centroids)
            labels = distances.argmin(axis=1)                                   # step 1: the nearest centroid
            history.append((centroids.copy(), labels, distances[np.arange(len(X)), labels].sum()))
            new_centroids = np.array([X[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
                                      for k in range(len(centroids))])          # step 2: the mean of every cluster
            if np.allclose(new_centroids, centroids):                           # nothing moved: converged
                break
            centroids = new_centroids
        return history


    def kmeans_plus_plus(X, k, rng):
        centroids = [X[rng.integers(len(X))]]                                  # the first centroid: a random point
        for _ in range(k - 1):
            nearest = squared_distances(X, np.array(centroids)).min(axis=1)    # squared distance to the nearest centroid
            centroids.append(X[rng.choice(len(X), p=nearest / nearest.sum())]) # far points are more likely
        return np.array(centroids)


    def best_kmeans(X, k, restarts=10):
        runs = [run_kmeans(X, kmeans_plus_plus(X, k, np.random.default_rng(seed)))[-1] for seed in range(restarts)]
        return min(runs, key=lambda run: run[2])                                # the run with the smallest WCSS


    def silhouette_score(X, labels):
        distances = np.sqrt(squared_distances(X, X))
        scores = []
        for i in range(len(X)):
            same = labels == labels[i]
            if same.sum() == 1:
                scores.append(0.0)
                continue
            a = distances[i, same].sum() / (same.sum() - 1)                    # mean distance inside its own cluster
            b = min(distances[i, labels == c].mean() for c in set(labels) if c != labels[i])   # to the nearest other
            scores.append((b - a) / max(a, b))
        return float(np.mean(scores))


    def draw_points(ax, X, labels=None, centroids=None, title=""):
        ax.scatter(*X.T, s=14, c="#9e9e9e" if labels is None else COLOURS[labels % len(COLOURS)], alpha=0.8)
        if centroids is not None:
            ax.scatter(*centroids.T, s=260, marker="X", c=COLOURS[:len(centroids)], edgecolors="black", linewidths=1.5)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])


    def draw_supervised_vs_unsupervised(X, labels):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
        draw_points(left, X, labels, title="Supervised: every point has a label (the colour)")
        draw_points(right, X, title="Unsupervised: only the points - find the groups")
        fig.tight_layout()
        plt.close(fig)
        return fig


    def draw_iterations(X, history, steps):
        fig, axes = plt.subplots(2, (len(steps) + 1) // 2, figsize=(4.2 * ((len(steps) + 1) // 2), 7.6))
        for ax, step in zip(axes.flat, steps):
            centroids, labels, wcss = history[step]
            draw_points(ax, X, labels, centroids, title=f"iteration {step}: WCSS = {wcss:.0f}")
            if step + 1 < len(history):                                          # where the centroids move next
                for old, new in zip(centroids, history[step + 1][0]):
                    ax.annotate("", new, old, arrowprops={"arrowstyle": "->", "lw": 2})
        fig.tight_layout()
        plt.close(fig)
        return fig


    def draw_wcss_curve(history):
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(range(len(history)), [wcss for _, _, wcss in history], "o-", color="#1f4e79")
        ax.set_xlabel("iteration")
        ax.set_ylabel("WCSS")
        ax.set_title("The cost goes down at every iteration, and then stops changing")
        plt.close(fig)
        return fig


    def draw_two_runs(X, good, bad):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, (name, run) in zip(axes, (("the start from section 3.2", good), ("another start", bad))):
            centroids, labels, wcss = run[-1]
            draw_points(ax, X, labels, centroids, title=f"{name}: converged with WCSS = {wcss:.0f}")
            ax.scatter(*run[0][0].T, s=120, marker="o", facecolors="none", edgecolors="black", linewidths=2)
        fig.tight_layout()
        plt.close(fig)
        return fig


    def draw_elbow_and_silhouette(X, ks):
        runs = {k: best_kmeans(X, k) for k in ks}
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 3.8))
        left.plot(ks, [runs[k][2] for k in ks], "o-", color="#1f4e79")
        left.set_xlabel("k")
        left.set_ylabel("WCSS")
        left.set_title("Elbow method: the curve bends at the right k")
        scores = {k: silhouette_score(X, runs[k][1]) for k in ks if k > 1}
        right.plot(list(scores), list(scores.values()), "o-", color="#c62828")
        right.set_xlabel("k")
        right.set_ylabel("average silhouette score")
        right.set_title("Silhouette: the highest score is the best k")
        best = max(scores, key=scores.get)
        for ax in (left, right):
            ax.axvline(best, color="gray", linestyle="--")
        fig.tight_layout()
        plt.close(fig)
        return fig


    def make_moons(n, rng):
        t = rng.uniform(0, np.pi, n)
        upper = np.c_[np.cos(t), np.sin(t)]
        lower = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
        return np.vstack([upper, lower]) + rng.normal(0, 0.08, (2 * n, 2))


    def draw_failures():
        rng = np.random.default_rng(1)
        moons = make_moons(150, rng)
        stripes = np.vstack([np.c_[rng.uniform(0, 10, 150), rng.normal(0, 0.3, 150)],
                             np.c_[rng.uniform(0, 10, 150), rng.normal(2, 0.3, 150)]])
        sizes = np.vstack([rng.normal([0, 0], 1.6, (300, 2)), rng.normal([3.6, 0], 0.4, (40, 2))])
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, (name, X) in zip(axes, (("two moons", moons), ("two long stripes", stripes),
                                        ("a big and a small cluster", sizes))):
            centroids, labels, _ = best_kmeans(X, 2)
            draw_points(ax, X, labels, centroids, title=f"{name}: k-means with k = 2")
        fig.tight_layout()
        plt.close(fig)
        return fig


    def agglomerative(X, linkage="complete"):
        # start with every point in its own cluster, and merge the two closest clusters N - 1 times
        distances = np.sqrt(squared_distances(X, X))
        combine = {"single": np.min, "complete": np.max, "average": np.mean}[linkage]
        clusters = {i: [i] for i in range(len(X))}
        merges = []                                                             # (cluster a, cluster b, distance, new id)
        while len(clusters) > 1:
            ids = list(clusters)
            a, b = min(((p, q) for i, p in enumerate(ids) for q in ids[i + 1:]),
                       key=lambda pair: combine(distances[np.ix_(clusters[pair[0]], clusters[pair[1]])]))
            height = combine(distances[np.ix_(clusters[a], clusters[b])])
            new_id = len(X) + len(merges)
            clusters[new_id] = clusters.pop(a) + clusters.pop(b)
            merges.append((a, b, height, new_id))
        return merges


    def draw_dendrogram(X, merges, cut_into):
        n = len(X)
        fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.4), width_ratios=[1, 1.4])
        # the clusters left after undoing the last (cut_into - 1) merges
        members = {i: [i] for i in range(n)}
        for a, b, _, new_id in merges[: n - cut_into]:
            members[new_id] = members.pop(a) + members.pop(b)
        labels = np.zeros(n, dtype=int)
        for colour, points in enumerate(members.values()):
            labels[points] = colour
        draw_points(left, X, labels, title=f"the points, cut into {cut_into} clusters")
        for i, (x, y) in enumerate(X):
            left.annotate(str(i + 1), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=9)
        # leaf order: follow the merges from the top, so that merged clusters stay next to each other
        order, children = [], {new_id: (a, b) for a, b, _, new_id in merges}

        def collect(node):
            if node < n:
                order.append(node)
            else:
                collect(children[node][0])
                collect(children[node][1])

        collect(merges[-1][3])
        x_of = {leaf: position for position, leaf in enumerate(order)}
        height_of = {leaf: 0.0 for leaf in range(n)}
        for a, b, height, new_id in merges:
            for child in (a, b):
                right.plot([x_of[child]] * 2, [height_of[child], height], color="#424242")
            right.plot([x_of[a], x_of[b]], [height] * 2, color="#424242")
            x_of[new_id], height_of[new_id] = (x_of[a] + x_of[b]) / 2, height
        cut = (merges[n - cut_into - 1][2] + merges[n - cut_into][2]) / 2
        right.axhline(cut, color="#c62828", linestyle="--")
        right.text(len(order) - 0.5, cut, f" cut → {cut_into} clusters", color="#c62828", va="bottom", ha="right")
        right.set_xticks(range(n), [str(leaf + 1) for leaf in order])
        right.set_xlabel("point")
        right.set_ylabel("distance when merged")
        right.set_title("dendrogram (complete linkage)")
        fig.tight_layout()
        plt.close(fig)
        return fig

    return (
        agglomerative,
        draw_dendrogram,
        draw_elbow_and_silhouette,
        draw_failures,
        draw_iterations,
        draw_supervised_vs_unsupervised,
        draw_two_runs,
        draw_wcss_curve,
        kmeans_plus_plus,
        make_blobs,
        run_kmeans,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # 1. Unsupervised learning

    ## 1.1 Learning without labels

    Everything so far (linear and logistic regression, kNN, Naive Bayes, decision trees) was **supervised learning** - every
    training example came with the **right answer** (a label), and the model learned to predict that answer.

    In **unsupervised learning** there are **no labels**, only the examples themselves. The task is to find **structure**
    in the data - groups, patterns, the most important directions, unusual points. Nobody tells the algorithm what to look
    for, or whether its answer is "correct".
    """)
    return


@app.cell
def _(draw_supervised_vs_unsupervised, make_blobs, np):
    _rng = np.random.default_rng(0)
    _X = make_blobs([[1.5, 4.0], [1.5, 1.0], [6.0, 2.5]], 80, [0.5, 0.6], _rng)
    draw_supervised_vs_unsupervised(_X, np.repeat([0, 1, 2], 80))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On the left, every point has a colour (its class), and a classifier learns where the colours are. On the right, the same
    points have no colours, but a person still sees three groups immediately. **Clustering** is the task of finding these
    groups automatically.

    | | Supervised learning | Unsupervised learning |
    |---|---|---|
    | **Data** | examples **and** labels $(x, y)$ | only examples $x$ |
    | **Goal** | predict the label of new examples | find structure in the data |
    | **Examples** | classification, regression | clustering, dimensionality reduction |
    | **Is the answer right?** | compare with the true labels (accuracy, MSE) | often no "true answer", which makes it harder to evaluate |
    | **Labels needed?** | yes - labelled data is often expensive to collect | no - unlabelled data is cheap and plentiful |

    ## 1.2 What unsupervised learning does

    **Clustering is the main problem of unsupervised learning**, and the topic of this lecture. Other common tasks, very briefly:

    - **Dimensionality reduction**: Let $D = \{x_1, \dots, x_N\}$ be the data that we have. Let every
    example have $M$ features $x_i = (a_1, \dots, a_M)$. We want to turn every example $x$ into an output $y$, such that $x$ with $M$ features becomes $y$ with $L < M$ features, which resembles the same example, but in lower dimension, trying to keep most of the information. The best-known method is **PCA - Principal Component Analysis**. Examples: draw data with 100 features as a 2D picture; compress data before giving it to a supervised model.

    - **Anomaly (outlier) detection**: learn what "normal" data looks like, and flag the examples that do not fit, for example a fraudulent credit card payment, or a faulty sensor reading.

    - **Association rules**: find items that often appear together, for example "people who buy bread and butter often also buy milk".

    ---

    # 2. Clustering

    ## 2.1 The clustering problem

    Given data samples $x_1, \dots, x_N$, clustering wants to **assign them to $K$ clusters** - groups of examples that are similar to each other and different from the examples in the other groups. In other words, we want to **partition** the dataset. $K$ may be given, or chosen automatically.

    ## 2.2 Clustering in practice

    - **Customer segmentation**: group customers by their shopping behaviour, then design a different offer for every group.
    - **Image compression**: group the colours of an image into $K$ clusters and replace every pixel with its cluster's mean
      colour - the image needs only $K$ colours.
    - **Organizing documents**: group news articles about the same event, or search results about the same topic.
    - **Biology and medicine**: find groups of genes with similar behaviour, or groups of patients with similar symptoms.

    ---

    # 3. The k-means algorithm

    ## 3.1 The idea

    k-means describes every cluster with one point - its **centroid** (also called the **mean**, since it
    will be the mean of the cluster's points, hence the name k-**means**). A data point belongs to the cluster of its **nearest** centroid.

    The algorithm is fairly simple:

    1. **Initialize** $K$ centroids, e.g. pick $K$ random data points.
    2. Repeat until nothing changes:
        - **Assignment step**: assign every point to its **nearest** centroid:

          $$y_i = \underset{k = 1, \dots, K}{\operatorname{argmin}} \; \text{Distance}(x_i, m_k)$$

        - **Update step**: move every centroid to the **mean** of the points assigned to it:

          $$m'_k = \frac{1}{N_k} \sum_{x_i \text{ assigned to } k} x_i$$

    - $x_i$ - the $i$-th data point
    - $y_i$ - the index of the cluster $x_i$ is assigned to
    - $m_k$ - the centroid of cluster $k$
    - $m'_k$ - the new position of the centroid of cluster $k$ after the update
    - $N_k$ - the number of points assigned to cluster $k$
    - the distance is usually the **Euclidean distance**, the same as in kNN

    ## 3.2 Running k-means

    Let us have three starting centroids (the **X** marks), all chosen in the bottom-left. Every point has the colour of its nearest centroid. The arrows show where the update step moves the centroids:
    """)
    return


@app.cell
def _(draw_iterations, make_blobs, np, run_kmeans):
    _rng = np.random.default_rng(0)
    three_groups = make_blobs([[1.5, 4.0], [1.5, 1.0], [6.0, 2.5]], 80, [0.5, 0.6], _rng)
    start = three_groups[np.random.default_rng(19).choice(len(three_groups), 3, replace=False)]
    demo_history = run_kmeans(three_groups, start)
    draw_iterations(three_groups, demo_history, steps=[0, 1, 2, 3, 4, 5])
    return demo_history, three_groups


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3.3 What k-means optimizes

    How good is a clustering? k-means measures it with the **within-cluster sum of squares (WCSS)**:

    $$\text{WCSS} = \sum_{k=1}^{K} \; \sum_{x_i \text{ assigned to } k} \| x_i - m_k \|^2$$

    - $\| x_i - m_k \|^2$ - the squared distance from a point to its own centroid
    - the sum goes over all points of all clusters
    - a small WCSS means **compact** clusters (but it says nothing about how well the clusters are separated from each other)

    It can be shown that at each iteration the WCSS is less than or equal to the WCSS at the previous iteration.
    """)
    return


@app.cell
def _(demo_history, draw_wcss_curve):
    draw_wcss_curve(demo_history)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **When do we stop, and will it always stop?** The WCSS never increases, and k-means **always converges**, usually in a few iterations. The algorithm can stop when the centroids no longer change. In practice it is still a good idea to also limit the number of iterations.

    k-means is a **local search** algorithm, like hill climbing. It starts from some solution and keeps improving it with small steps until no step helps. **And like every local search, it can get stuck in a local optimum.**

    ---

    # 4. Does it always work?

    ## 4.1 Local optima

    Unfortunately, no. Let us look at the same data, but with a different start - two centroids in the right group, and one between the two left
    groups (the black circles are the starting positions):
    """)
    return


@app.cell
def _(draw_two_runs, run_kmeans, three_groups):
    good_run = run_kmeans(three_groups, [[1.2, 0.6], [1.7, 0.8], [2.0, 1.0]])
    bad_run = run_kmeans(three_groups, [[5.8, 2.0], [6.2, 3.0], [1.5, 2.5]])
    draw_two_runs(three_groups, good_run, bad_run)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With the bad start, k-means converges to a clearly wrong answer. The right group is split in two, and the two left groups are merged into one. It **stops** there, because no single step improves the WCSS. This is a **local optimum**, the WCSS (≈ 510) is more than three times the WCSS of the good solution (≈ 148). This means that **the result of k-means depends on the starting centroids**.

    ## 4.2 Random restarts

    We can do the same fix as for hill climbing - **run k-means several times** from different random starts, **keep track of the best
    solution so far** (the one with the smallest WCSS), and return it. 10 restarts are a common default.

    ## 4.3 k-means++

    Bad starts happen when centroids start **close to each other**. **k-means++** spreads the starting centroids out, and the rest of the algorithm is the same:

    1. Pick the first centroid, which is a random data point.
    2. For every data point, compute $D(x_i)$ - its distance to the **nearest** centroid so far.
    3. Pick the next centroid at random, where a point's chance is proportional to $D(x_i)^2$. Points far from all of the current centroids are much more likely to be chosen.
    4. Repeat steps 2 - 3 until there are $K$ centroids.

    Let us compare 20 runs of k-means with random starting points vs k-means++ and see how often each one gets stuck on the same data:
    """)
    return


@app.cell
def _(kmeans_plus_plus, np, run_kmeans, three_groups):
    _results = {"random data points": [], "k-means++": []}
    for _seed in range(20):
        _rng = np.random.default_rng(_seed)
        _random_start = three_groups[_rng.choice(len(three_groups), 3, replace=False)]
        _results["random data points"].append(run_kmeans(three_groups, _random_start)[-1][2])
        _results["k-means++"].append(run_kmeans(three_groups, kmeans_plus_plus(three_groups, 3, _rng))[-1][2])
    for _name, _wcss in _results.items():
        _stuck = sum(w > 200 for w in _wcss)
        print(f"{_name:>18}: stuck in a local optimum in {_stuck} of 20 runs, best WCSS {min(_wcss):.0f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    k-means++ gets stuck less often, but not never. In practice both ideas are used together, **k-means++ used along with a few random restarts**.

    ---

    # 5. How many clusters?

    k-means needs $K$ as input - a **hyperparameter**. For unsupervised learning, since we do not have labels, **we cannot use cross-validation to compare different values of K**. We need to think of a different way to select the best value of K.

    - **The elbow method**: run k-means for $K = 1, 2, 3, \dots$ and plot the WCSS. The WCSS **always** decreases with more
      clusters (with $K = N$, every point is its own cluster and WCSS = 0), so we cannot just take the minimum. Instead, look
      for the **elbow** - the $K$ after which adding clusters stops helping much.
    - **Silhouette analysis**: for every point $i$, compare
        - $a(i)$ - the average distance to the other points of **its own** cluster (how well it fits in)
        - $b(i)$ - the average distance to the points of the **nearest other** cluster (how well it is separated)

      $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

      $s(i)$ is a number between −1 and 1. When it is close to **1**, it means the point is well inside its cluster and far from the others, which is good. When it is around **0**, it is near the border between two clusters. When it is **negative**, the point is probably in the wrong cluster. The average $s(i)$ over all points is the **silhouette score**. We will choose **the $K$ with the highest silhouette score.**

    After running k-means++ with random restarts for $K = 1, \dots, 8$, we can plot both criteria. Both agree that $K = 4$ is the best choice:
    """)
    return


@app.cell
def _(draw_elbow_and_silhouette, make_blobs, np):
    four_groups = make_blobs([[1, 1], [5, 1.5], [2, 5], [6, 5.5]], 60, 0.7, np.random.default_rng(4))
    draw_elbow_and_silhouette(four_groups, ks=list(range(1, 9)))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # 6. When k-means fails

    k-means assigns every point to the nearest centroid, so the clusters that form are always **round, compact and of similar size**. If the real clusters do not look like this, k-means fails, as we can see in the examples below:
    """)
    return


@app.cell
def _(draw_failures):
    draw_failures()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Like kNN, k-means uses distances, so **the features must be scaled**, otherwise the feature with the biggest
    numbers decides the clusters alone. Hierarchical clustering with single linkage (section 8) can find clusters of any shape.

    ---

    # 7. Variants of k-means

    | Variant | What changes | When to use it |
    |---|---|---|
    | **k-means** | the centroid is the **mean** | squared Euclidean distance; numerical features |
    | **k-medians** | the centroid is the **median** of every feature | Manhattan distance; more robust to outliers |
    | **k-medoids** | the centroid must be one of the **data points** (the most central one) | any distance measure |
    | **k-modes** | the centroid is the **mode** (the most common value) of every feature; the distance is the number of mismatching features | categorical features |
    | **soft k-means** | every point belongs to every cluster with a **probability** | overlapping clusters |

    The **mean** is the point with the smallest total **squared** distance to a group of numbers, and the **median** is the point with the smallest total **absolute** distance.

    **Hard vs soft assignment**: k-means makes a **hard** decision - every point belongs to exactly one cluster. A point
    exactly between two clusters still goes 100% to one of them. Soft clustering gives probabilities instead, e.g. "60% cluster 1, 40% cluster 2". **Gaussian mixture models** go one step further - every cluster can also be stretched (an ellipse instead of a circle).

    ---

    # 8. Hierarchical clustering

    k-means needs $K$ and returns $K$ cluster centres. **Hierarchical clustering** does not need $K$, it returns a tree, called a **dendrogram**. We can cut it at any level to get any number of clusters. We can build a dendrogram in two different ways:

    - **Divisive** (top down): start with all the data in one cluster and split recursively.
    - **Agglomerative** (bottom up): start with every point in its own cluster, then repeatedly find the **two closest clusters** and merge them.

    In both strategies **we still need to decide when to stop**, which is the same as choosing where to cut the tree (see below).

    Hierarchical clustering methods require us to specify how we measure "closeness" between clusters. There are several options to measure how close two clusters are (the **linkage**):

    | Linkage | Distance between clusters $G_1$ and $G_2$ |
    |---|---|
    | **Single** | the **closest** pair of points: $\min_{i \in G_1, j \in G_2} d_{ij}$ |
    | **Complete** | the **farthest** pair of points: $\max_{i \in G_1, j \in G_2} d_{ij}$ |
    | **Group average** | the **average** of all pairs: $\frac{1}{N_{G_1} N_{G_2}} \sum_{i \in G_1} \sum_{j \in G_2} d_{ij}$ |

    Different linkages can give different clusters. Here are 12 points, merged with complete linkage:
    """)
    return


@app.cell
def _(agglomerative, draw_dendrogram, make_blobs, np):
    _points = make_blobs([[1, 1], [4, 1.5], [2.5, 4]], 4, 0.6, np.random.default_rng(8))
    draw_dendrogram(_points, agglomerative(_points, linkage="complete"), cut_into=3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    How to read the dendrogram:

    - At the bottom, every point is its own cluster
    - Every horizontal line is a **merge** of two clusters (the black horizontal lines, not the red line in the plot)
    - The **height** of the merge is the distance between the two clusters at that moment (measured by the linkage)
    - Lower merges join similar clusters, and higher merges join not that similar clusters
    - A long vertical gap before the next merge means the clusters below it are well separated

    Cutting the tree with a horizontal line gives a clustering. For example, if the red line (which we choose) crosses 3 vertical lines, it gives 3
    clusters. A higher cut gives fewer clusters, a lower cut more. This means **we can choose the number of clusters after seeing the tree**.

    ---

    # 9. Comparison with other algorithms

    | | k-means | kNN | Decision tree | Naive Bayes |
    |---|---|---|---|---|
    | **Kind** | **unsupervised** - clustering | supervised | supervised | supervised |
    | **Labels needed?** | no | yes | yes | yes |
    | **What "k" / "K" means** | the number of **clusters** | the number of **neighbours** | - | - |
    | **Uses distances?** | yes - to the centroids | yes - to all training points | no | no |
    | **Feature scaling** | essential | essential | not needed | not needed |
    | **Training** | iterative (local search), must restart | none | greedy splitting | counting |
    | **Result** | $K$ centroids + a cluster for every point | a prediction for a new point | a tree of questions | a table of probabilities |
    | **Shape it handles** | round, similar-size clusters | any boundary | axis-aligned rectangles | depends on the features |

    **k-means and kNN** both have a "k" and both use distances, but they solve different problems.
    kNN **predicts labels** from labelled neighbours, k-means **creates groups** from unlabelled data.

    ---

    # 10. Pros and cons of k-means

    | Pros | Cons |
    |---|---|
    | very simple to understand and to implement | $K$ must be chosen in advance (elbow, silhouette, or a practical decision) |
    | fast - every iteration only compares points with $K$ centroids | gets stuck in local optima - needs random restarts / k-means++ |
    | always converges, usually in a few iterations | finds only round, compact clusters of similar size |
    | works on large datasets | sensitive to outliers - one far point pulls a mean away |
    | the result is easy to interpret - $K$ centroids | the features must be scaled |
    | new points are easy to assign, we look at the nearest centroid | only numerical features (we can use k-modes for categorical ones) |
    | | every point must belong to a cluster, even noise and outliers |

    ---

    # 11. Summary

    | Concept | In one sentence |
    |---|---|
    | **Unsupervised learning** | learning from data without labels - finding structure instead of predicting answers |
    | **Clustering** | partition the data into groups of similar examples - the main unsupervised task |
    | **k-means** | assign every point to its nearest centroid, move every centroid to the mean of its points and repeat |
    | **WCSS** | the total squared distance from the points to their centroids - what k-means minimizes |
    | **Local optima** | a bad start gives a bad result. Fix with random restarts and k-means++ |
    | **Choosing K** | the elbow of the WCSS curve, or the highest silhouette score |
    | **Hierarchical clustering** | merge (or split) clusters step by step into a dendrogram and then cut it at any level |
    | **Linkage** | single (closest pair), complete (farthest pair), average |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # 12. Homework: k-means clustering

    **k-means on synthetic data**, implemented from scratch (no machine learning libraries). The exact requirements are in the assignment.

    ## 12.1 Tactics to try

    - **Generate the data yourself**: a few groups of points around chosen centres (as in this notebook) - then you know the
      true number of clusters and can check the result.
    - **Plot every iteration**: the points coloured by cluster, and the centroids. Most bugs are obvious in a picture.
    - **Stopping**: stop when no point changes its cluster, and also set a maximum number of iterations.
    - **Empty clusters**: a centroid can end up with no points assigned to it. Keep it where it was, or move it to a random
      point - but do not divide by zero when computing the mean.
    - **Restarts**: run several times from different starts and keep the result with the smallest WCSS. Try k-means++ for the
      starts and compare how often each start gets stuck.
    - **Choosing K**: plot the WCSS for several values of $K$ (the elbow) and compute the silhouette score.
    - **Scaling**: if your features have different ranges, standardize them first.
    """)
    return


if __name__ == "__main__":
    app.run()
