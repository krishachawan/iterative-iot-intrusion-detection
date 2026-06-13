#!/usr/bin/env python
# coding: utf-8

# In[23]:


import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("✅ Environment ready")
print("TensorFlow:", tf.__version__)
print("Num GPUs:", len(tf.config.list_physical_devices('GPU')))


# In[24]:


df = pd.read_csv("/data/mpstme-shlok/IoT_Intrusion.csv", low_memory=False)

print("✅ Dataset loaded")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist()[:15], "...")


# In[46]:


# ============================================================
# Cell 2 — Use Correct Attack Column
# ============================================================
# Use the correct attack column
attack_col = 'label'

print("Using attack column:", attack_col)
print("Sample attack types:", df[attack_col].unique()[:10])

# Normalize attack labels - convert to lowercase and handle any missing values
df[attack_col] = df[attack_col].fillna("none").astype(str).str.lower()

# Create the _attack_type column
df["_attack_type"] = np.where(
    df[attack_col].isin(["normal", "benign", "none", "0"]),
    "none",
    df[attack_col]
).astype(str)

print("✅ Attack types distribution:")
print(df["_attack_type"].value_counts().head(10))


# In[48]:


# ============================================================
# Encode categorical features
# ============================================================
categorical_cols = df_feat.select_dtypes(include=['object']).columns.tolist()
print("Categorical columns to encode:", categorical_cols)

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_feat[col] = le.fit_transform(df_feat[col].astype(str))
    label_encoders[col] = le

# ============================================================
# Scale numeric features
# ============================================================
numeric_cols = df_feat.select_dtypes(include=['int64', 'float64']).columns.tolist()
scaler = StandardScaler()
df_feat[numeric_cols] = scaler.fit_transform(df_feat[numeric_cols])

# ============================================================
# Split features and labels
# ============================================================
X = df_feat.values
y = LabelEncoder().fit_transform(df["_attack_type"])  # Encode attack labels

# Train / Validation / Test split
from sklearn.model_selection import train_test_split

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print("✅ Shapes:")
print("X_train:", X_train.shape, "y_train:", y_train.shape)
print("X_val:", X_val.shape, "y_val:", y_val.shape)
print("X_test:", X_test.shape, "y_test:", y_test.shape)

# ============================================================
# Compute class weights
# ============================================================
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = dict(enumerate(class_weights))
print("✅ Class weights:", class_weight_dict)


# In[49]:


# ============================================================
# Cell 4 — Sequence Building & Label Encoding
# ============================================================

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Use all features and raw labels
X_all = X
y_all = df["_attack_type"].values  # raw string labels

# Sequence parameters
seq_len, stride, H = 32, 4, 1
X_seqs, y_seqs = [], []

# Build sequences
for start in range(0, len(X_all) - (seq_len + H), stride):
    end = start + seq_len
    target_idx = end + H
    X_seqs.append(X_all[start:end])
    y_seqs.append(y_all[target_idx])   # raw string labels

X_seqs, y_seqs = np.array(X_seqs), np.array(y_seqs)
print("✅ Sequences created:", X_seqs.shape, "Labels:", y_seqs.shape)

# Encode string labels to integers
le_seq = LabelEncoder()
y_seqs_encoded = le_seq.fit_transform(y_seqs)
n_classes_seq = len(le_seq.classes_)
print(f"✅ Number of classes: {n_classes_seq}")
print(f"Sample class names: {list(le_seq.classes_)[:10]}")

# Split sequences into train, validation, test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X_seqs, y_seqs_encoded, test_size=0.3, random_state=42, stratify=y_seqs_encoded
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print("✅ Dataset shapes after split:")
print("X_train:", X_train.shape, "y_train:", y_train.shape)
print("X_val:", X_val.shape, "y_val:", y_val.shape)
print("X_test:", X_test.shape, "y_test:", y_test.shape)


# In[43]:


# Add this after Cell 4 (Sequence Building)
print("=== BEFORE ENCODING ===")
unique_labels = np.unique(y_seqs)
print(f"Unique labels in sequences: {len(unique_labels)}")
print("Sample labels:", unique_labels[:10])

# Check if all these labels exist in y_all
missing_labels = [label for label in unique_labels if label not in y_all]
print(f"Labels in sequences but not in y_all: {len(missing_labels)}")
if missing_labels:
    print("Example missing labels:", missing_labels[:5])


# In[50]:


# ============================================================
# Cell 5 — Encode Labels AFTER Sequences + Split
# ============================================================

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split

# -------------------------
# 1️⃣ Fit encoder on all labels
# -------------------------
le = LabelEncoder()
le.fit(y_all)            # fit on full dataset to avoid unseen labels later
y_enc = le.transform(y_seqs)
n_classes = len(le.classes_)

# -------------------------
# 2️⃣ Split dataset
# -------------------------
# Preserve sequence order; use shuffle=True if order doesn't matter
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X_seqs, y_enc, test_size=0.3, shuffle=False
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, shuffle=False
)

# -------------------------
# 3️⃣ Compute class weights
# -------------------------
cls_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
class_weight = {i: w for i, w in enumerate(cls_weights)}

# -------------------------
# 4️⃣ Verification
# -------------------------
print("Final verification:")
print(f"Model output dimension: {n_classes}")
print(f"Training labels range: {np.min(y_train)} - {np.max(y_train)}")
print(f"Validation labels range: {np.min(y_val)} - {np.max(y_val)}")
print(f"Test labels range: {np.min(y_test)} - {np.max(y_test)}")

# Assertions to catch out-of-range labels
assert np.max(y_train) < n_classes, "Training labels out of range!"
assert np.max(y_val) < n_classes, "Validation labels out of range!"
assert np.max(y_test) < n_classes, "Test labels out of range!"

# -------------------------
# 5️⃣ Summary
# -------------------------
print("✅ Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)
print("✅ Classes:", n_classes, "| Class names:", list(le.classes_)[:10])
print("✅ Class weights:", class_weight)


# In[51]:


# ============================================================
# Cell 6 — Model Definition (Updated)
# ============================================================

from tensorflow import keras
from tensorflow.keras import layers, models, regularizers

# Input layer
inp = layers.Input(shape=(seq_len, X_train.shape[2]))

# LSTM layers with dropout and optional L2 regularization
x = layers.LSTM(128, return_sequences=True, kernel_regularizer=regularizers.l2(1e-4))(inp)
x = layers.Dropout(0.3)(x)
x = layers.LSTM(64, kernel_regularizer=regularizers.l2(1e-4))(x)

# Fully connected layer
x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)

# Output layer
out = layers.Dense(n_classes, activation="softmax")(x)

# Define model
model = models.Model(inputs=inp, outputs=out)

# Compile model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Summary
model.summary()

# Note:
# When training, pass class weights to handle imbalance:
# model.fit(..., class_weight=class_weight)


# In[52]:


# ============================================================
# Cell 7 — Training (10 epochs, save final model locally)
# ============================================================

import tensorflow as tf
import numpy as np
import random
from tensorflow import keras

# -------------------------
# 1️⃣ Set seed for reproducibility (optional)
# -------------------------
seed = 42
tf.random.set_seed(seed)
np.random.seed(seed)
random.seed(seed)

# -------------------------
# 2️⃣ Define callbacks
# -------------------------
callbacks = [
    keras.callbacks.ModelCheckpoint(
        "final_model_updated_da_paper.keras",  # ✅ save with requested name
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=8,
        min_lr=1e-6,
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True,
        verbose=1
    )
]

# -------------------------
# 3️⃣ Train model
# -------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=5,             # 👈 reduced for quick test
    batch_size=64,         # 👈 GPU-friendly batch size
    class_weight=class_weight,  # handle imbalanced classes
    verbose=1,
    callbacks=callbacks
)

# -------------------------
# 4️⃣ Save final model explicitly (optional but ensures saved copy)
# -------------------------
model.save("final_model_updated_da_paper.keras")
print("✅ Training complete. Model saved as 'final_model_updated_da_paper.keras'")


# In[42]:


import numpy as np

max_allowed_index = model.layers[0].input_dim - 1  # max index the embedding can handle
bad_indices = np.where(X_train > max_allowed_index)

if len(bad_indices[0]) > 0:
    print("⚠️ Found out-of-range indices in X_train!")
    print("Indices in array:", bad_indices)
    print("Values:", X_train[bad_indices])
else:
    print("✅ All X_train indices are within range")


# In[ ]:





# In[ ]:





# In[ ]:




