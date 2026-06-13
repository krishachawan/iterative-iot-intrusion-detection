# Iterative Deep Learning-Based IoT Intrusion Detection Framework

## Overview

This repository contains the implementation of an iterative Deep Neural Network (DNN) framework for IoT intrusion detection. The project focuses on developing and optimizing multiple neural network architectures to accurately distinguish malicious and benign network traffic while reducing false alarms and missed attacks.

The framework was developed using TensorFlow and Keras and evaluated on the UNSW-NB15 dataset.

---

## Dataset

**Dataset:** UNSW-NB15

- Approximately 2.54 million network flow records
- 49 original features
- Preprocessed into a 14-dimensional feature vector
- Contains both normal and malicious network traffic samples

Dataset Link:
https://research.unsw.edu.au/projects/unsw-nb15-dataset

---

## Model Evolution

| Model | Description |
|---------|------------|
| V0 | Initial architecture |
| V1 | Baseline DNN |
| V2 | Recall-Optimized Model |
| V3 | F1-Optimized Model |
| V4 | State-of-the-Art Model |
| V5 (V8) | Final Optimized DNN |

---

## Architecture

The proposed framework consists of:

- Data preprocessing and feature engineering
- Deep Neural Network with stacked dense layers
- GELU activation functions
- Batch Normalization layers
- Hyperparameter tuning
- Performance evaluation

---

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

---

## Performance Metrics

### V1 (Baseline)

- Accuracy: 0.87
- F1 Score: 0.87

### V2 (Recall-Optimized)

- Accuracy: 0.79
- F1 Score: 0.84

### V3 (F1-Optimized)

- Accuracy: 0.87
- F1 Score: 0.88

### V4 (State-of-the-Art)

- Accuracy: 0.87
- F1 Score: 0.89
- Missed Attacks (FN): 775
- False Alarms (FP): 1331

### V5 (Optimized DNN)

- Accuracy: 0.87
- F1 Score: 0.88
- Missed Attacks (FN): 997
- False Alarms (FP): 1102

---

## Repository Structure

```
.
├── Model V0
├── Model V1
├── Model V2
├── Model V3
├── Model V4
├── Model V5 (Known as V8)
└── Predictive_Threat_Intelligence_Model.ipynb
```

---

## Key Features

- Binary intrusion detection
- Iterative model optimization
- Hyperparameter tuning
- Stable deep neural network training
- Reduced false negatives and false alarms
- Comparative analysis across multiple model versions

---

## Research Publication

**Title:** An Iterative Framework for Deep Learning-Based IoT Intrusion Detection

**Conference:** DACS 2025 – International Conference on Data Analytics and Cyber Security

**Venue:** SRM University-AP, Andhra Pradesh, India

**Publication Status:** Accepted and Presented

(Springer Proceedings publication pending)

---

## Future Work

- Residual connections
- Self-attention mechanisms
- Explainable AI techniques
- Real-time intrusion detection
- Ensemble architectures

---
