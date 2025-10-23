# Graph Neural Networks with a modified node aggregation approach based on Dynamic Self-Organizing Maps

This repository contains the official implementation of my **M.Sc. thesis project**,  
which focuses on improving Graph Neural Networks (GCNs) using a **Self-Organizing Map (SOM)**-based node aggregation approach.

---

##  Project Overview

Traditional GCNs often aggregate neighbor information through simple mean/sum pooling,  
which may ignore topological diversity.  
In this work, I propose a **dynamic SOM-based aggregation mechanism**  
that organizes node embeddings on a 2D map to capture richer spatial relationships.

---

##  Datasets

Experiments were conducted on multiple TU datasets for graph classification and link prediction:

- PTC_MR  
- NCI1  
- PROTEINS  
- ENZYMES  
- D&D  

All datasets are automatically downloaded using **PyTorch Geometric** (`torch_geometric.datasets.TUDataset`).

---

##  Model Architecture

- **GCN Encoder** – Two-layer GCN with ReLU and Dropout (p=0.3)  
- **SOM Module** – Dynamic self-organizing layer that groups node embeddings  
- **Classifier / Link Predictor** – Linear layer or MLP decoder depending on experiment  
- **Loss Function** – Binary Cross Entropy with Logits (BCEWithLogitsLoss)

---

##  Requirements

Create a Python environment and install the following:

```bash
pip install torch torch_geometric scikit-learn matplotlib numpy
