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
app = marimo.App(width="medium", app_title="AI - Neural Networks")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Neural Networks

    **Agenda**

    1. Where neural networks fit
    2. The artificial neuron
    3. Networks of neurons
    4. Training a neural network
    5. Overfitting
    6. Deep learning
    7. Neural networks in practice
    8. Comparison with other algorithms
    9. Pros and cons
    10. Summary
    11. Homework
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup: imports and helper code

    The helpers generate the toy datasets, train small neural networks and draw the figures. You do not need to understand
    the helper code.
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

    CLASS_COLOURS = {0: "#c62828", 1: "#1f4e79"}


    def make_moons(n, rng, noise=0.15):
        # two interleaving half circles, labelled 0 and 1
        t = rng.uniform(0, np.pi, n)
        X = np.vstack([np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)]])
        return X + rng.normal(0, noise, (2 * n, 2)), np.r_[np.zeros(n), np.ones(n)]


    def make_circles(n, rng):
        # class 0 on a small circle, class 1 on a bigger circle around it
        radius = np.r_[rng.normal(1.0, 0.2, n), rng.normal(2.2, 0.25, n)]
        angle = rng.uniform(0, 2 * np.pi, 2 * n)
        return np.c_[radius * np.cos(angle), radius * np.sin(angle)], np.r_[np.zeros(n), np.ones(n)]


    # ---------- a small neural network, written with numpy only ----------

    def activate(z, kind):
        if kind == "tanh":
            return np.tanh(z)
        if kind == "sigmoid":
            return 1 / (1 + np.exp(-z))
        return z                                                         # "linear": no activation function


    def activation_slope(a, kind):
        # the slope of the activation function, written with its output a
        if kind == "tanh":
            return 1 - a**2
        return np.ones_like(a)


    def initialize(layer_sizes, rng):
        # one (weights, biases) pair per layer; small random weights, biases 0
        return [(rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_out)), np.zeros(n_out))
                for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:])]


    def forward_pass(params, X, hidden="tanh"):
        # the outputs of every layer, starting with the input itself; the output neuron uses the sigmoid
        outputs = [X]
        for k, (W, b) in enumerate(params):
            outputs.append(activate(outputs[-1] @ W + b, "sigmoid" if k == len(params) - 1 else hidden))
        return outputs


    def compute_loss(y_pred, y):
        # cross-entropy
        p = np.clip(y_pred[:, 0], 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


    def train_network(X, y, layer_sizes, epochs, learning_rate, hidden="tanh", X_val=None, y_val=None, snapshots=()):
        params = initialize(layer_sizes, np.random.default_rng(0))
        losses, val_losses, saved = [], [], {}
        for epoch in range(epochs + 1):
            if epoch in snapshots:
                saved[epoch] = [(W.copy(), b.copy()) for W, b in params]
            outputs = forward_pass(params, X, hidden)                             # 1. forward pass
            losses.append(compute_loss(outputs[-1], y))                           # 2. the loss
            if X_val is not None:
                val_losses.append(compute_loss(forward_pass(params, X_val, hidden)[-1], y_val))
            if epoch == epochs:
                break
            delta = (outputs[-1] - y[:, None]) / len(y)
            for k in range(len(params) - 1, -1, -1):                              # 3. backward pass, last layer first
                W, b = params[k]
                gradient_W, gradient_b = outputs[k].T @ delta, delta.sum(axis=0)
                if k > 0:
                    delta = (delta @ W.T) * activation_slope(outputs[k], hidden)
                params[k] = (W - learning_rate * gradient_W, b - learning_rate * gradient_b)   # 4. update
        return {"params": params, "losses": losses, "val_losses": val_losses, "snapshots": saved}


    def predict_network(params, X, hidden="tanh"):
        return forward_pass(params, X, hidden)[-1][:, 0]


    def accuracy(params, X, y, hidden="tanh"):
        return np.mean((predict_network(params, X, hidden) > 0.5) == y)


    # ---------- drawing ----------

    def draw_classes(ax, X, y):
        for label, marker in ((0, "o"), (1, "s")):
            ax.scatter(*X[y == label].T, c=CLASS_COLOURS[label], marker=marker, s=18, edgecolors="white",
                       linewidths=0.5)


    def draw_boundary(ax, params, X, y, hidden="tanh", title=""):
        # background: the predicted probability of class 1; black line: where it is 0.5 (the decision boundary)
        x1, x2 = np.meshgrid(np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 200),
                             np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 200))
        p = predict_network(params, np.c_[x1.ravel(), x2.ravel()], hidden).reshape(x1.shape)
        ax.contourf(x1, x2, p, levels=np.linspace(0, 1, 11), cmap="RdBu", alpha=0.35)
        if p.min() < 0.5 < p.max():
            ax.contour(x1, x2, p, levels=[0.5], colors="black", linewidths=1.5)
        draw_classes(ax, X, y)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])


    def draw_neuron():
        fig, ax = plt.subplots(figsize=(9, 3.6))
        for i, y in enumerate([2.0, 1.0, 0.0]):
            ax.add_patch(plt.Circle((0, y), 0.3, facecolor="#e3f2fd", edgecolor="black"))
            ax.text(0, y, f"$x_{i + 1}$", ha="center", va="center", fontsize=13)
            ax.annotate("", (2.6, 1.0 + (y - 1.0) * 0.25), (0.32, y),
                        arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#424242"})
            ax.text(1.4, 1.0 + (y - 1.0) * 0.62 + 0.12, f"$w_{i + 1}$", ha="center", fontsize=13, color="#c62828")
        ax.add_patch(plt.Circle((3.2, 1.0), 0.62, facecolor="#fff3c4", edgecolor="black", lw=1.5))
        ax.text(3.2, 1.08, r"$\Sigma$", ha="center", va="center", fontsize=22)
        ax.text(3.2, 0.62, r"$+\,b$", ha="center", va="center", fontsize=12, color="#c62828")
        ax.annotate("", (4.5, 1.0), (3.84, 1.0), arrowprops={"arrowstyle": "->", "lw": 1.5})
        ax.text(4.15, 1.15, "$z$", ha="center", fontsize=13)
        ax.add_patch(plt.Rectangle((4.5, 0.6), 0.9, 0.8, facecolor="#c8e6c9", edgecolor="black", lw=1.5))
        ax.text(4.95, 1.0, "$f$", ha="center", va="center", fontsize=16)
        ax.annotate("", (6.3, 1.0), (5.42, 1.0), arrowprops={"arrowstyle": "->", "lw": 1.5})
        ax.text(6.4, 1.0, r"$\hat{y} = f(z)$", va="center", fontsize=14)
        ax.text(0, -0.7, "inputs", ha="center", fontsize=10)
        ax.text(1.4, -0.7, "weights", ha="center", fontsize=10, color="#c62828")
        ax.text(3.2, -0.7, "weighted sum\n+ bias", ha="center", fontsize=10)
        ax.text(4.95, -0.7, "activation\nfunction", ha="center", fontsize=10)
        ax.text(6.9, -0.7, "output", ha="center", fontsize=10)
        ax.set_xlim(-0.6, 8.0)
        ax.set_ylim(-1.2, 2.6)
        ax.set_aspect("equal")
        ax.axis("off")
        plt.close(fig)
        return fig


    def draw_activations():
        z = np.linspace(-5, 5, 400)
        functions = [
            ("sigmoid", 1 / (1 + np.exp(-z)), r"$\frac{1}{1 + e^{-z}}$ - between 0 and 1"),
            ("tanh", np.tanh(z), "between -1 and 1"),
            ("ReLU", np.maximum(z, 0), r"$\max(0, z)$"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(16, 3.4))
        for ax, (name, values, formula) in zip(axes, functions):
            ax.axhline(0, color="#bdbdbd", lw=0.8)
            ax.axvline(0, color="#bdbdbd", lw=0.8)
            ax.plot(z, values, color="#1f4e79", lw=2.5)
            ax.set_title(f"{name}: {formula}")
            ax.set_xlabel("z")
        fig.tight_layout()
        plt.close(fig)
        return fig


    def draw_gates(gates):
        corners = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        targets = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "XOR": [0, 1, 1, 0]}
        x1, x2 = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        for ax, name in zip(axes, ("AND", "OR", "XOR")):
            if name in gates:
                (w1, w2), b = gates[name]
                ax.contourf(x1, x2, 1 / (1 + np.exp(-(w1 * x1 + w2 * x2 + b))), levels=[-0.5, 0.5, 1.5],
                            colors=["#ef9a9a", "#90caf9"], alpha=0.5)
                ax.plot([-0.5, 1.5], [-(w1 * -0.5 + b) / w2, -(w1 * 1.5 + b) / w2], color="black", lw=2)
                ax.set_title(f"{name}: $w = ({w1}, {w2})$, $b = {b}$")
            else:
                ax.set_title(f"{name}: no straight line separates the classes")
            for (a, c), target in zip(corners, targets[name]):
                ax.scatter(a, c, s=300, c=CLASS_COLOURS[target], marker="os"[target], edgecolors="black", zorder=3)
                ax.annotate(f"({a}, {c}) → {target}", (a, c), xytext=(0, 18), textcoords="offset points",
                            ha="center", fontsize=10)
            ax.set_xlim(-0.5, 1.5)
            ax.set_ylim(-0.5, 1.5)
            ax.set_aspect("equal")
            ax.set_xlabel("$x_1$")
            ax.set_ylabel("$x_2$")
        fig.tight_layout()
        plt.close(fig)
        return fig


    def draw_xor_network(hidden_1, hidden_2, output):
        def sigmoid_neuron(w, b, X):
            return 1 / (1 + np.exp(-(X @ np.array(w) + b)))

        corners = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        targets = np.array([0, 1, 1, 0])
        hidden = np.c_[sigmoid_neuron(*hidden_1, corners), sigmoid_neuron(*hidden_2, corners)]
        x1, x2 = np.meshgrid(np.linspace(-0.5, 1.5, 300), np.linspace(-0.5, 1.5, 300))
        grid = np.c_[x1.ravel(), x2.ravel()]
        network = sigmoid_neuron(*output, np.c_[sigmoid_neuron(*hidden_1, grid), sigmoid_neuron(*hidden_2, grid)])
        network = network.reshape(x1.shape)
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
        left.contourf(x1, x2, network, levels=[-0.5, 0.5, 1.5], colors=["#ef9a9a", "#90caf9"], alpha=0.5)
        for (w, b), name, colour in ((hidden_1, "hidden neuron 1 (OR)", "#2e7d32"),
                                     (hidden_2, "hidden neuron 2 (NAND)", "#ef6c00")):
            left.plot([-0.5, 1.5], [-(w[0] * -0.5 + b) / w[1], -(w[0] * 1.5 + b) / w[1]], color=colour, lw=2.5,
                      label=name)
        for (a, c), target in zip(corners, targets):
            left.scatter(a, c, s=300, c=CLASS_COLOURS[target], marker="os"[target], edgecolors="black", zorder=3)
            left.annotate(f"({a}, {c})", (a, c), xytext=(0, 18), textcoords="offset points", ha="center")
        left.legend(loc="upper right", fontsize=9)
        left.set_title("input space: each hidden neuron draws one line")
        left.set_xlabel("$x_1$")
        left.set_ylabel("$x_2$")
        (w1, w2), b = output
        right.axhspan(-0.5, 1.5, color="#ef9a9a", alpha=0.25)
        right.fill_between([-0.5, 1.5], [-(w1 * -0.5 + b) / w2, -(w1 * 1.5 + b) / w2], 1.5, color="#90caf9",
                           alpha=0.6)
        right.plot([-0.5, 1.5], [-(w1 * -0.5 + b) / w2, -(w1 * 1.5 + b) / w2], color="black", lw=2,
                   label="output neuron (AND)")
        for (h1, h2), target in zip(map(tuple, hidden), targets):
            right.scatter(h1, h2, s=300, c=CLASS_COLOURS[target], marker="os"[target], edgecolors="black", zorder=3)
        labels = {}
        for (a, c), (h1, h2) in zip(corners, hidden):
            labels.setdefault((h1, h2), []).append(f"({a}, {c})")
        for (h1, h2), names in labels.items():
            right.annotate("from " + " and ".join(names), (h1, h2), xytext=(0, 18), textcoords="offset points",
                           ha="center")
        right.legend(loc="lower left", fontsize=9)
        right.set_title("hidden space: now one line is enough")
        right.set_xlabel("$h_1$ (output of hidden neuron 1)")
        right.set_ylabel("$h_2$ (output of hidden neuron 2)")
        for ax in (left, right):
            ax.set_xlim(-0.5, 1.5)
            ax.set_ylim(-0.5, 1.5)
            ax.set_aspect("equal")
        fig.tight_layout()
        plt.close(fig)
        return fig


    def draw_network(layer_sizes, names):
        fig, ax = plt.subplots(figsize=(10, 4.6))
        positions = [[(layer * 3.0, y) for y in np.linspace(-(n - 1) / 2, (n - 1) / 2, n)]
                     for layer, n in enumerate(layer_sizes)]
        for left_layer, right_layer in zip(positions[:-1], positions[1:]):
            for x1, y1 in left_layer:
                for x2, y2 in right_layer:
                    ax.plot([x1, x2], [y1, y2], color="#9e9e9e", lw=0.9, zorder=1)
        for layer, nodes in enumerate(positions):
            colour = "#e3f2fd" if layer == 0 else "#c8e6c9" if layer == len(positions) - 1 else "#fff3c4"
            for x, y in nodes:
                ax.add_patch(plt.Circle((x, y), 0.3, facecolor=colour, edgecolor="black", zorder=2))
            ax.text(layer * 3.0, -max(layer_sizes) / 2 - 0.4, names[layer], ha="center", va="top", fontsize=10)
        n_params = sum(n_in * n_out + n_out for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]))
        ax.set_title(f"layers {layer_sizes}: {n_params} weights and biases to learn")
        ax.set_xlim(-0.8, 3.0 * (len(layer_sizes) - 1) + 0.8)
        ax.set_ylim(-max(layer_sizes) / 2 - 1.4, max(layer_sizes) / 2 + 0.3)
        ax.set_aspect("equal")
        ax.axis("off")
        plt.close(fig)
        return fig


    def draw_capacity(X, y, X_test, y_test):
        setups = [("no activation function, 20 neurons", [2, 20, 1], "linear"),
                  ("1 hidden neuron", [2, 1, 1], "tanh"),
                  ("3 hidden neurons", [2, 3, 1], "tanh"),
                  ("20 hidden neurons", [2, 20, 1], "tanh")]
        fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
        for ax, (name, sizes, hidden) in zip(axes, setups):
            params = train_network(X, y, sizes, 3000, 1.0, hidden=hidden)["params"]
            draw_boundary(ax, params, X, y, hidden,
                          f"{name}\ntest accuracy {accuracy(params, X_test, y_test, hidden):.0%}")
        fig.tight_layout()
        plt.close(fig)
        return fig


    def draw_training_progress(X, y, epochs=(0, 20, 200, 3000)):
        result = train_network(X, y, [2, 10, 1], epochs[-1], 1.0, snapshots=epochs)
        fig, axes = plt.subplot_mosaic([[str(e) for e in epochs], ["loss"] * len(epochs)], figsize=(16, 7.5),
                                       height_ratios=[1, 0.75])
        for epoch in epochs:
            params = result["snapshots"][epoch]
            draw_boundary(axes[str(epoch)], params, X, y,
                          title=f"epoch {epoch}: loss {result['losses'][epoch]:.3f}, "
                                f"accuracy {accuracy(params, X, y):.0%}")
        loss_ax = axes["loss"]
        loss_ax.plot(range(len(result["losses"])), result["losses"], color="#1f4e79", lw=2)
        for epoch in epochs:
            loss_ax.axvline(epoch, color="#bdbdbd", linestyle=":")
        loss_ax.set_xscale("symlog", linthresh=10)
        loss_ax.set_xlim(0, epochs[-1])
        loss_ax.set_xlabel("epoch (log scale)")
        loss_ax.set_ylabel("cross-entropy loss")
        loss_ax.set_title("The loss curve")
        fig.tight_layout()
        plt.close(fig)
        return fig


    def draw_overfitting(X, y, X_test, y_test, epochs=6000, learning_rate=0.3):
        sizes = [2, 50, 50, 1]
        full = train_network(X, y, sizes, epochs, learning_rate, X_val=X_test, y_val=y_test)
        best = int(np.argmin(full["val_losses"]))
        early = train_network(X, y, sizes, best, learning_rate)["params"]
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
        axes[0].plot(full["losses"], color="#4f81bd", lw=2, label="training loss")
        axes[0].plot(full["val_losses"], color="#f79646", lw=2, label="validation loss")
        axes[0].axvline(best, color="gray", linestyle="--")
        axes[0].text(best, max(full["val_losses"]) * 0.9, f"  early stopping\n  (epoch {best})", va="top")
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("cross-entropy loss")
        axes[0].legend(loc="center right")
        draw_boundary(axes[1], early, X, y, title=f"stopped at epoch {best}\n"
                                                   f"train accuracy {accuracy(early, X, y):.0%}, "
                                                   f"validation {accuracy(early, X_test, y_test):.0%}")
        draw_boundary(axes[2], full["params"], X, y, title=f"trained for {epochs} epochs\n"
                                                           f"train accuracy {accuracy(full['params'], X, y):.0%}, "
                                                           f"validation {accuracy(full['params'], X_test, y_test):.0%}")
        fig.tight_layout()
        plt.close(fig)
        return fig


    def draw_model_sizes():
        models = [("our XOR network\n(this lecture)", 9, "9"), ("LeNet-5\n(1998)", 6e4, "60 thousand"),
                  ("AlexNet\n(2012)", 6e7, "60 million"), ("GPT-2\n(2019)", 1.5e9, "1.5 billion"),
                  ("GPT-3\n(2020)", 1.75e11, "175 billion")]
        fig, ax = plt.subplots(figsize=(10, 3.8))
        ax.bar([name for name, _, _ in models], [size for _, size, _ in models], color="#1f4e79")
        for i, (_, size, label) in enumerate(models):
            ax.text(i, size * 1.6, label, ha="center", fontsize=10)
        ax.set_yscale("log")
        ax.set_ylim(1, 1e13)
        ax.set_ylabel("weights and biases (log scale)")
        ax.set_title("The number of learned parameters, approximately")
        plt.close(fig)
        return fig

    return (
        draw_activations,
        draw_capacity,
        draw_gates,
        draw_model_sizes,
        draw_network,
        draw_neuron,
        draw_overfitting,
        draw_training_progress,
        draw_xor_network,
        make_circles,
        make_moons,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # 1. Where neural networks fit

    A **neural network** is:

    - **supervised learning** - it learns from labelled examples
    - used for **classification** and for **regression**
    - **parametric** - the structure (the number of layers and neurons) is chosen before training, and training finds the values of its **weights**
    - used for tasks such as recognizing images and speech, translating text and chatbots

    ---

    # 2. The artificial neuron

    ## 2.1 Inspiration from the brain

    The human brain has about 86 billion **neurons**, each connected to thousands of others. A neuron receives electrical signals from other neurons, and some connections are stronger than others. If the incoming signal of a neuron is strong enough, the neuron "fires" and sends a signal to the next neurons. **Learning** changes the strength of the connections.

    An **artificial neuron** copies this idea. It adds up its inputs, each multiplied by a
    **weight** (the strength of the connection), and passes the result through an **activation function** that decides how strongly it "fires".

    ## 2.2 The neuron
    """)
    return


@app.cell
def _(draw_neuron):
    draw_neuron()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A neuron with inputs $x_1, \dots, x_n$ computes:

    $$z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b \qquad\qquad \hat{y} = f(z)$$

    - $x_1, \dots, x_n$ are the **inputs** for the neuron - they can be the outputs of other neurons
    - $w_1, \dots, w_n$ are the **weights** that the inputs are multiplied by, producing a weighted sum
    - $b$ is the **bias** - it is added to the weighted sum, independently of the inputs
    - $z$ is the resulting **weighted sum + the bias**
    - $f$ is the **activation function** - it turns $z$ into the neuron's output $\hat{y}$

    The weights and the bias are the **learnable parameters** - training finds their values.
    """)
    return


@app.cell
def _(np):
    def sigmoid(z):                 # the activation function
        return 1 / (1 + np.exp(-z))


    def neuron(x, w, b, activation):
        z = np.dot(w, x) + b                 # the weighted sum of the inputs, plus the bias
        return activation(z).round(3)        # the activation function decides the output


    _x = np.array([2.0, 1.0, 0.5])     # the inputs
    _w = np.array([0.4, -0.6, 1.0])    # the weights
    _b = 0.1                           # the bias

    print("z =", np.dot(_w, _x) + _b)
    print("output with the sigmoid (y = f(z)):", neuron(_x, _w, b=_b, activation=sigmoid))
    return neuron, sigmoid


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.3 Activation functions

    The activation function decides how the weighted sum becomes the output:
    """)
    return


@app.cell
def _(draw_activations):
    draw_activations()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **Sigmoid**: returns a number between 0 and 1. Used in the **output** neuron when we want a
      probability.
    - **tanh**: like the sigmoid, but between −1 and 1.
    - **ReLU** (Rectified Linear Unit): 0 for negative $z$, $z$ itself for positive $z$. Very simple and fast, and the **default choice** for hidden neurons in large networks.

    ## 2.4 One neuron as a logic gate

    A neuron with two inputs and the sigmoid can compute the boolean functions **AND** and **OR**. The inputs are 0 or 1,
    and we read the output as 1 when it is above 0.5 - which happens exactly when $w_1 x_1 + w_2 x_2 + b > 0$. Large
    weights push the output close to 0 or 1. The weights below are chosen by hand:
    """)
    return


@app.cell
def _(draw_gates, neuron, np, sigmoid):
    gates = {"AND": ([10, 10], -15), "OR": ([10, 10], -5)}    # (weights, bias) for every gate
    corners = [(0, 0), (0, 1), (1, 0), (1, 1)]                 # all possible inputs

    for _name, (_w, _b) in gates.items():
        print(f"{_name:>3}:", [f"{x} → {neuron(np.array(x), np.array(_w), _b, sigmoid)}" for x in corners])
    draw_gates(gates)
    return (corners,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **AND**: $10 x_1 + 10 x_2 - 15 > 0$ only when both inputs are 1.
    - **OR**: $10 x_1 + 10 x_2 - 5 > 0$ when at least one input is 1.

    The equation $w_1 x_1 + w_2 x_2 + b = 0$, which is the decision boundary, is a **straight line**. So **one neuron
    can only separate the classes with a straight line**, just like logistic regression.

    **XOR** (exclusive or: 1 when the inputs are different) is the classic problem. (0, 1) and (1, 0) must be on one side, (0, 0) and (1, 1) on the other. No straight line can do that, so **a single neuron cannot compute XOR**. The solution is to use **more than one neuron**.

    ---

    # 3. Networks of neurons

    ## 3.1 Solving XOR with a hidden layer

    XOR can be written with gates that one neuron **can** compute:

    $$\text{XOR}(x_1, x_2) = \text{AND}\big(\text{OR}(x_1, x_2), \; \text{NAND}(x_1, x_2)\big)$$

    - **OR** - at least one input is 1
    - **NAND** (not AND) - not both inputs are 1
    - both are true exactly when the inputs are different

    So we build a small **network**: two neurons compute OR and NAND from the inputs, and a third neuron combines their outputs with AND:
    """)
    return


@app.cell
def _(corners, draw_xor_network, neuron, np, sigmoid):
    or_neuron = ([10, 10], -5)        # (weights, bias)
    nand_neuron = ([-10, -10], 15)
    and_neuron = ([10, 10], -15)


    def xor_network(x):
        h1 = neuron(x, *or_neuron, sigmoid)                    # hidden neuron 1
        h2 = neuron(x, *nand_neuron, sigmoid)                  # hidden neuron 2
        return neuron(np.array([h1, h2]), *and_neuron, sigmoid)   # the output neuron gets the hidden outputs as inputs


    print("XOR:", [f"{x} → {xor_network(np.array(x))}" for x in corners])
    draw_xor_network(or_neuron, nand_neuron, and_neuron)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This picture is the key idea of neural networks:

    - **Left**: each hidden neuron draws its own straight line. The network outputs close to 1 (blue) in the band between the two lines,
      which no single line could describe.
    - **Right**: the same four points, but described by the outputs of the hidden neurons $(h_1, h_2)$ instead of
      $(x_1, x_2)$. (0, 1) and (1, 0) both land on the same point, close to (1, 1), and in this new representation **one straight line** can separate the classes.

    > **The hidden layer transforms the data into a new representation, in which the problem becomes easy.** Here we chose
    > the weights by hand. In practice, **training finds them automatically**.

    ## 3.2 Layers

    A neural network organizes neurons into **layers**:

    - the **input layer** - not real neurons and without parameters, it just holds the features of the example
    - one or more **hidden layers** - every neuron takes all the outputs of the previous layer as its inputs.
    - the **output layer** - the prediction

    Every neuron is connected to every neuron of the next layer. This is a **fully connected** network (also called a **multi-layer perceptron**, MLP). Each connection has its own weight, and each neuron has its own bias:
    """)
    return


@app.cell
def _(draw_network):
    draw_network([2, 4, 4, 1], ["input layer\n(2 features)", "hidden layer 1\n(4 neurons)",
                                "hidden layer 2\n(4 neurons)", "output layer\n(1 neuron)"])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The number of parameters between two layers with $n_{in}$ and $n_{out}$ neurons is $n_{in} \cdot n_{out} + n_{out}$.

    In the above example, this is $(2 \cdot 4 + 4) + (4 \cdot 4 + 4) + (4 \cdot 1 + 1) = 12 + 20 + 5 = 37$.

    **The forward pass**: to make a prediction, the input goes through the network **layer by layer**, from left to right.
    Every neuron of a layer computes its weighted sum of the previous layer's outputs, plus its bias, and applies the
    activation function. For a whole layer at once:

    $$h = f(W x + b)$$

    - $x$ - the outputs of the previous layer (for the first hidden layer, the input features) - **a vector**
    - $W$ - the weights of the layer, where each row holds the weights of one neuron of this layer - **a matrix**
    - $b$ - the biases of the layer, one per output neuron - **a vector**
    - $f$ - the activation function, applied to every neuron separately
    - $h$ - the outputs of the layer, one per neuron, which become the inputs of the next layer - **a vector**

    A whole layer is one **matrix multiplication**. Graphics cards (GPUs) are very fast at multiplying matrices, which is a
    big reason why large networks became possible.

    ## 3.3 Why the activation function must not be linear

    Without an activation function, every layer computes a weighted sum of weighted sums - which is again just a weighted
    sum. **Any number of linear layers is equivalent to a single linear layer**, so the network can still only draw a
    straight line, no matter how many neurons it has. The activation function is what makes the network **nonlinear** -
    the "bend" that lets it learn curved boundaries.

    ## 3.4 What more neurons give

    Below, one class inside a ring of the other class. All networks have one hidden layer and are
    trained in the same way:
    """)
    return


@app.cell
def _(draw_capacity, make_circles, np):
    _rng = np.random.default_rng(0)
    circles_X, circles_y = make_circles(150, _rng)
    circles_X_test, circles_y_test = make_circles(150, _rng)
    draw_capacity(circles_X, circles_y, circles_X_test, circles_y_test)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **No activation function**: 20 hidden neurons, but the result is a straight line.
    - **1 hidden neuron** (with tanh): still one straight line.
    - **3 hidden neurons**: now we have a non-linear boundary.
    - **20 hidden neurons**: a boundary that follows the ring closely.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3.5 The output layer

    The output layer depends on what we want to predict, and the **loss** must match it:

    | Task | Output layer | Loss |
    |---|---|---|
    | **Regression** (a number) | 1 neuron, no activation function | mean squared error (MSE) |
    | **Binary classification** (yes / no) | 1 neuron, **sigmoid** - the probability of class 1 | cross-entropy |
    | **Multi-class classification** ($K$ classes) | $K$ neurons, **softmax** - one probability per class | cross-entropy |

    **Softmax** turns $K$ numbers (one score per class) into $K$ probabilities that add up to 1:

    $$P(\text{class } k) = \frac{e^{z_k}}{e^{z_1} + e^{z_2} + \dots + e^{z_K}}$$

    - $z_k$ is the score (the weighted sum) of output neuron $k$
    - $e^{z_k}$ makes every score positive, and a bigger score stays bigger
    - dividing by the sum makes the probabilities add up to 1
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # 4. Training a neural network

    ## 4.1 The loss and gradient descent

    Training works exactly as in the introduction to machine learning:

    - the **loss** measures how wrong the predictions are - MSE for regression, cross-entropy for classification
    - **gradient descent** repeatedly moves every weight a small step **downhill** on the loss:

    $$w \leftarrow w - \alpha \cdot \frac{\partial \, Loss}{\partial w}$$

    - $\frac{\partial \, Loss}{\partial w}$ - the **gradient**: how much the loss changes when $w$ changes a little
    - $\alpha$ - the **learning rate**, the size of the step

    The only new problem: a network has many weights, spread over many layers. For a weight in the first layer, how much does this weight change the loss at the very end of the network? This is what **backpropagation** answers.

    ## 4.2 Backpropagation

    A change of a weight in the first layer changes the output of its neuron, which changes the next layer, which changes
    the output, which changes the loss, which is a **chain** of effects. This is why we must use **the chain rule** from calculus.

    **Example:**
    one input $x$, one hidden neuron $h$, one output neuron $\hat{y}$, both with the sigmoid:

    $$x \xrightarrow{} h = \sigma(w_1 x + b_1) \xrightarrow{} \hat{y} = \sigma(w_2 h + b_2) \longrightarrow Loss = (\hat{y} - y)^2$$

    How does the loss change when $w_1$ changes?

    $$\frac{\partial \, Loss}{\partial w_1} = \underbrace{\frac{\partial \, Loss}{\partial \hat{y}}}_{\text{loss vs output}} \cdot \underbrace{\frac{\partial \hat{y}}{\partial h}}_{\text{output vs hidden}} \cdot \underbrace{\frac{\partial h}{\partial w_1}}_{\text{hidden vs } w_1}$$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In a big network, **backpropagation** does this for every weight efficiently:

    1. **Forward pass**: compute and remember the output of every neuron, from the input to the loss.
    2. **Backward pass**: start from the loss and go **backwards**, layer by layer.

    This way, one backward pass gives the gradients of **all** the weights, and costs about as much as one forward pass.
    The error is "propagated back" through the network, and this is where the name comes from.

    ## 4.3 The training loop

    1. **Initialize** the weights with small random numbers, and the biases with 0. The weights must differ: with identical weights, all the neurons of a layer would compute and learn exactly the same thing.
    2. **Forward pass**: compute the network's predictions for the training examples.
    3. **Loss**: measure how wrong they are.
    4. **Backward pass**: compute the gradient of the loss for every weight and bias (backpropagation).
    5. **Update**: use gradient descent to move every weight and bias a small step against its gradient.
    6. **Repeat** steps 2 - 5. One pass over all the training data is called an **epoch**.

    A network with one hidden layer of 10 neurons, learning to separate two interleaving half circles:
    """)
    return


@app.cell
def _(draw_training_progress, make_moons, np):
    moons_X, moons_y = make_moons(100, np.random.default_rng(0))
    draw_training_progress(moons_X, moons_y)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **Epoch 0**: the weights are random - the predicted probabilities are close to 50% everywhere (pale colours), and
      the boundary is a random line.
    - **Epoch 20**: the loss has dropped, but the boundary is still almost a straight line.
    - **Epoch 200**: the boundary starts to bend around the moons.
    - **Epoch 3000**: the boundary follows the moons, and the loss is close to 0.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.4 Hyperparameters and scaling

    Things we choose before training (for example using cross-validation):

    - the **architecture**: how many hidden layers, and how many neurons in each
    - the **activation function** of the hidden layers
    - the **learning rate**: too small leads to very slow training and too large leads to the loss jumping around
    - the **number of epochs**

    **Scale the inputs** (e.g. standardize every feature to mean 0 and standard deviation 1). Gradient descent works much better when all the features have similar ranges, and very large positive or negative input values push sigmoid and tanh neurons into their flat parts, where their gradient is close to 0.

    ---

    # 5. Overfitting

    A network with many neurons can learn almost any boundary, including one that goes around every single noisy training
    point. Below we can see a network with two hidden layers of 50 neurons (2,751 parameters) on only 60 noisy training points:
    """)
    return


@app.cell
def _(draw_overfitting, make_moons, np):
    _rng = np.random.default_rng(2)
    _X, _y = make_moons(30, _rng, noise=0.3)                 # 60 noisy training points
    _X_test, _y_test = make_moons(300, _rng, noise=0.3)      # 600 validation points
    draw_overfitting(_X, _y, _X_test, _y_test)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - The **training loss** keeps falling towards 0. In the end, every training point is classified correctly.
    - The **validation loss** falls at first, then **rises**: after a few hundred epochs, the network starts to overfit.

    How to fight overfitting:

    - **More training data** - the best fix, when possible.
    - **Early stopping** - watch the validation loss during training, and keep the weights from the epoch where it was lowest.
    - **A smaller network** - fewer layers or neurons.
    - **Regularization** - add a penalty for large weights to the loss.
    - **Dropout (for neural networks only)** - during training, randomly switch off a part of the neurons at every step. The network cannot rely on any single neuron, and has to learn more robust features.

    ---

    # 6. Deep learning

    **Deep learning** is machine learning with **deep** neural networks, which are networks with **many** hidden layers, usually trained on large amounts of data.

    ## 6.1 Learning the features

    In all the previous lectures, **we** chose the features - for example the humidity and the wind for the tennis data. For images, sound or text, good features are very hard to design by hand, because we do not know which numbers describe "a cat" in a photo made of millions of pixels.

    A deep network learns the features **by itself**, layer by layer. In a network that recognizes images:

    - the **first layers** learn to detect simple patterns, like edges and colour changes
    - the **middle layers** combine them into textures and shapes - circles, stripes, corners
    - the **last layers** combine those into parts of objects - eyes, wheels, letters - and finally into whole objects

    Each layer builds more abstract features from the features of the layer before it. The raw input goes in, and the
    network discovers which features matter for the task.

    ## 6.2 Modern networks

    The number of learned parameters has grown enormously:
    """)
    return


@app.cell
def _(draw_model_sizes):
    draw_model_sizes()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6.3 Networks for different kinds of data

    The fully connected network from this lecture is the basic building block. For special kinds of data there are special
    architectures, built from the same neurons, weights and backpropagation:

    - **Convolutional neural networks (CNNs)** - for **images**
    - **Recurrent neural networks (RNNs)** - for **sequences** (text, speech, time series)
    - **Transformers** - originally for **text**, but now also for **images and sound** - the basis of **large language models (LLMs)** like ChatGPT, Claude and Gemini - huge networks trained to predict the next word on enormous amounts of text.

    ---

    # 7. Neural networks in practice

    - **Images**: unlocking a phone with your face, finding tumours in medical scans, self-driving cars.
    - **Speech**: voice assistants, automatic subtitles.
    - **Text**: machine translation, chatbots and AI assistants, spam and content filtering.
    - **Games**: AlphaGo (2016) beat one of the best Go players in the world. It used a neural network as its **evaluation function** - the function that we wrote by hand for chess in the games lecture was **learned** from games instead.
    - **Recommendations**: which video, song or product to show next.
    - **Science**: AlphaFold predicts the 3D shape of proteins from their sequence.

    > **IMPORTANT: Neural networks are the best choice for images, sound and text, especially with a lot of data. For tabular
    > data (tables of features, like the datasets in this course), gradient-boosted trees like XGBoost are usually as good or
    > better, and much easier to train.**

    ---

    # 8. Comparison with other algorithms

    | | Logistic regression | kNN | Naive Bayes | Decision trees (+ boosting) | Neural network |
    |---|---|---|---|---|---|
    | **Parametric?** | yes - $n + 1$ weights | no - stores the data | yes - a table of probabilities | no - the tree grows with the data | yes - but often millions of weights |
    | **Training** | gradient descent | none | counting | greedy splitting | gradient descent + backpropagation - slow |
    | **Prediction** | fast | slow | fast | fast | fast (one forward pass) |
    | **Shape of the boundary** | a straight line | any shape | depends on the features | rectangles | any shape |
    | **Feature scaling** | helps | essential | not needed | not needed | essential |
    | **Data needed** | little | moderate | little | moderate | a lot |
    | **Interpretable?** | yes - the weights | "similar examples" | yes - the probabilities | very - if-then rules | hardly - a "black box" |
    | **Typical use** | simple baseline | small data, similarity | text, fast baseline | tabular data | images, sound, text |

    - **Logistic regression = one neuron.** A network without hidden layers is logistic regression (or linear regression,
      without the sigmoid). The hidden layers are what add the flexibility.
    - Like **kNN** and **decision trees**, a network can learn any shape of boundary - but it does it with a fixed number of
      weights, and it learns its own features.
    - Like **k-means**, training is a **local search** (gradient descent): it can end in a local minimum, and the result
      depends on the random start.

    ---

    # 9. Pros and cons of neural networks

    | Pros | Cons |
    |---|---|
    | can learn almost any shape of function | needs a lot of training data |
    | learns its own features from raw data (pixels, sound, text) | training is slow and expensive (time, GPUs, energy) |
    | gets better with more data, where other models stop improving | many hyperparameters: layers, neurons, learning rate, epochs, ... |
    | the best results for images, speech and text | a "black box" - hard to explain why it made a prediction |
    | one model for regression, classification, many outputs at once | overfits easily on small datasets |
    | fast predictions once trained | training can fail: a bad learning rate or initialization, local minima |
    | a trained network can be reused for a similar task (fine-tuning) | the inputs must be scaled |
    | | often beaten by gradient-boosted trees on small tabular datasets |

    ---

    # 10. Summary

    | Concept | In one sentence |
    |---|---|
    | **Neuron** | a weighted sum of the inputs plus a bias, passed through an activation function |
    | **Activation function** | the nonlinear "bend" - without it, any network is just one straight line |
    | **Layers** | input → hidden layers → output; every neuron gets all the outputs of the previous layer |
    | **Hidden layer** | computes new features, in which the problem becomes easier (XOR) |
    | **Forward pass** | compute the prediction layer by layer, from the input to the output |
    | **Backpropagation** | the chain rule, from the loss backwards - the gradients of all the weights in one pass |
    | **Training** | forward pass, loss, backward pass, update - repeated for many epochs |
    | **Initialization** | small random weights - identical weights would make all neurons identical |
    | **Overfitting** | early stopping, regularization, dropout, more data |
    | **Deep learning** | networks with many layers that learn their own features from raw data |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # 11. Homework: neural networks for boolean functions

    The topic from the course programme: a neural network that learns the boolean functions **OR**, **AND** and **XOR**,
    implemented from scratch (no machine learning libraries). The exact requirements are in the assignment.

    ## 11.1 Tactics to try

    - **The data** is tiny: the 4 inputs (0, 0), (0, 1), (1, 0), (1, 1), and the target for each from the truth table.
    - **Start with a single neuron** (no hidden layer) with the sigmoid. It should learn AND and OR. Then try XOR and watch
      it fail - its predictions stay around 0.5 for at least some of the inputs.
    - **Add a hidden layer** for XOR. Two hidden neurons are enough in theory, but training can get stuck in a local minimum;
      with 3 - 4 hidden neurons it gets stuck much less often. If it gets stuck, try another random start.
    - **Initialize with small random weights**, not zeros (section 4.3).
    - **Watch the loss**: print it every few hundred epochs - it should go down. XOR can take thousands of epochs.
    - **Learning rate**: try a few values (e.g. 0.1, 0.5, 1.0) and compare the loss curves.
    - **Check the result**: print the network's output for all 4 inputs - they should be close to 0 or 1, matching the
      truth table.
    """)
    return


if __name__ == "__main__":
    app.run()
