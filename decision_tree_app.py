import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier, plot_tree

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(page_title="Advanced Decision Tree Tuner", layout="wide")

st.title("🌳 Advanced Decision Tree Classifier Visualizer")
st.write("Tune **every** major parameter to see its effect on the model.")

# ----------------:----------------------------------
# SIDEBAR CONTROLS (ALL PARAMETERS)
# --------------------------------------------------
st.sidebar.header("Control Panel")

# 1. Quality of Split
criterion = st.sidebar.selectbox("Criterion (Quality of split)", ["gini", "entropy", "log_loss"])
splitter = st.sidebar.selectbox("Splitter (Strategy)", ["best", "random"])

# 2. Tree Depth & Growth
max_depth = st.sidebar.slider("Max Depth", 1, 30, 3, help="None means nodes are expanded until all leaves are pure.")
min_samples_split = st.sidebar.slider("Min Samples Split", 2, 50, 2)
min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 50, 1)
min_weight_fraction_leaf = st.sidebar.slider("Min Weight Fraction Leaf", 0.0, 0.5, 0.0)

# 3. Features & Randomness
max_features = st.sidebar.selectbox("Max Features", [None, "sqrt", "log2"])
random_state = st.sidebar.number_input("Random State (Seed)", value=42)

# 4. Pruning
ccp_alpha = st.sidebar.number_input("Complexity Parameter (ccp_alpha)", value=0.0, step=0.01, format="%.5f")

run_button = st.sidebar.button("Run Algorithm", use_container_width=True)

# --------------------------------------------------
# DATASET GENERATION
# --------------------------------------------------
X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_clusters_per_class=1,
    class_sep=1.2,
    random_state=42
)

# --------------------------------------------------
# MODEL TRAINING & VISUALIZATION
# --------------------------------------------------
if run_button:
    # Initialize model with ALL parameters
    clf = DecisionTreeClassifier(
        criterion=criterion,
        splitter=splitter,
        max_depth=max_depth if max_depth > 0 else None,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        min_weight_fraction_leaf=min_weight_fraction_leaf,
        max_features=max_features,
        random_state=random_state,
        ccp_alpha=ccp_alpha
    )
    
    clf.fit(X, y)
    accuracy = clf.score(X, y)

    st.success(f"Model Trained! Training Accuracy: {accuracy:.2%}")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📈 Decision Boundary")
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
        
        Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)

        fig, ax = plt.subplots()
        ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu')
        ax.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k", cmap='RdYlBu')
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        st.pyplot(fig)

    with col2:
        st.subheader("🌳 Tree Structure")
        fig2, ax2 = plt.subplots(figsize=(12, 8))
        plot_tree(
            clf,
            feature_names=["F1", "F2"],
            class_names=["C0", "C1"],
            filled=True,
            rounded=True,
            fontsize=10,
            ax=ax2
        )
        st.pyplot(fig2)
else:
    st.info("Adjust the parameters in the sidebar and click 'Run Algorithm' to see the results.")