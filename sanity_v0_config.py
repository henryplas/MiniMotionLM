# sanity_v0_config.py
from config_v0 import TRAIN_SHARDS, CODEBOOK_PATH, MAX_AGENTS, TOKEN_WINDOW

print("Num shards:", len(TRAIN_SHARDS))
print("First shard:", TRAIN_SHARDS[0])
print("Codebook:", CODEBOOK_PATH)
print("Max agents:", MAX_AGENTS)
print("Token window:", TOKEN_WINDOW)
