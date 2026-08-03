# ==================================
# GCN Configuration
# ==================================

# Training Parameters
LEARNING_RATE = 0.001
EPOCHS = 300
WEIGHT_DECAY = 5e-4

# Model Architecture
INPUT_FEATURES = 18
HIDDEN_CHANNELS = 32
OUTPUT_CLASSES = 2

# GAT Parameters
ATTENTION_HEADS = 8
DROPOUT = 0.5

# Dataset Split
TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10

# Random Seed
RANDOM_SEED = 42

# Save Paths
GCN_MODEL_PATH = "saved_model/fraud_gcn_model.pt"
GAT_MODEL_PATH = "saved_model/fraud_gat_model.pt"