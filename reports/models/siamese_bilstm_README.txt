How to load the Siamese BiLSTM:

import torch, numpy as np
from pathlib import Path

ckpt = torch.load("reports\models\siamese_bilstm.pt", map_location="cpu")
emb = np.load("reports\models\embedding_matrix.npy")

# Rebuild model class (same architecture), then:
#   model = SiameseBiLSTM(emb, hidden=128, dropout=0.3)
#   model.load_state_dict(ckpt["state_dict"]); model.eval()
# Keep tokenizer: use ckpt["stoi"], ckpt["itos"], and ckpt["max_len"] to encode new text.
# Use ckpt["threshold"] to get labels from probabilities.
