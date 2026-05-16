"""Configuration for the federated graph learning toy project."""

SEED = 42

# Synthetic graph settings
NUM_NODES = 180
NUM_CLASSES = 3
FEATURE_DIM = 16
EDGE_PROB_INTRA = 0.18
EDGE_PROB_INTER = 0.025

# Federated learning settings
NUM_CLIENTS = 3
FED_ROUNDS = 20
LOCAL_EPOCHS = 5
LEARNING_RATE = 0.03
WEIGHT_DECAY = 5e-4
HIDDEN_DIM = 32
DROPOUT = 0.30

# Train / validation / test split on the full graph
TRAIN_RATIO = 0.50
VAL_RATIO = 0.20

# Output paths
FED_HISTORY_PATH = "results/fed_graph_history.csv"
CENTRALIZED_HISTORY_PATH = "results/centralized_history.csv"
FED_FIGURE_PATH = "figures/fed_graph_accuracy.png"
