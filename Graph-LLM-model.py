import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
from transformers import pipeline
import torch
import json
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
import pandas as pd
import os
import time
import numpy as np
from sklearn.preprocessing import StandardScaler

# --- CONFIGURATION ---
DATA_PATH = "/Users/nadeemyousaf/Documents/PhD_documents/MTU Ireland PhD Apply/Publications/first-paper/CICIDS2017/TrafficLabelling "
CLEANED_FILE = "cleaned_data.csv"
# ---------------------

# --- Phase 5: GAT Model Definition ---
class GAT_IDS(nn.Module):
    def __init__(self, num_nodes, hidden=64, num_features=80):
        super().__init__()
        # Step 5.1: Trainable Node Embeddings
        self.node_emb = nn.Embedding(num_nodes, hidden)
        
        # Step 5.2: GAT Layers
        # We need to return attention weights for XAI
        self.gat1 = GATConv(hidden, hidden, heads=4)  
        self.gat2 = GATConv(hidden*4, hidden, heads=1)

        # Edge Classifier
        # Input: Node_src (hidden) + Node_dst (hidden) + Edge_Attr (num_features)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden*2 + num_features, 128),
            nn.ReLU(),
            nn.Linear(128, 2) # Binary Classification
        )

    def forward(self, n_id, edge_index, edge_attr, return_att=False):
        # Generate node embeddings for the nodes in the batch
        # n_id contains the global node IDs for the nodes in this subgraph
        device = edge_index.device
        x = self.node_emb(n_id)
        
        # GAT Message Passing
        # Layer 1
        if return_att:
            x, (edge_index_att, alpha) = self.gat1(x, edge_index, return_attention_weights=True)
        else:
            x = self.gat1(x, edge_index)
            
        x = F.relu(x)
        
        # Layer 2
        x = self.gat2(x, edge_index)  # Final node embeddings

        # Edge Classification
        src, dst = edge_index
        edge_emb = torch.cat([x[src], x[dst], edge_attr], dim=1)
        out = self.edge_mlp(edge_emb)
        
        if return_att:
            return out, (edge_index_att, alpha)
        return out

def check_gpu():
    print("="*60)
    print("Checking M1 GPU Availability (PyTorch)")
    print("="*60)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✅ M1 GPU Detected (MPS Backend Available)")
    else:
        device = torch.device("cpu")
        print("⚠️  No M1 GPU Detected. Running on CPU.")
    print(f"Using device: {device}")
    print("="*60)
    return device

def build_graph(directory=DATA_PATH, filename=CLEANED_FILE):
    file_path = os.path.join(directory, filename)
    print(f"\nLoading cleaned data from: {file_path}")
    
    if not os.path.exists(file_path):
        print(f"❌ Error: File {file_path} not found. Please run datacleaner.py first.")
        return None

    start_time = time.time()
    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} rows in {time.time() - start_time:.2f}s")

    # --- Step 3.1: Extract Unique Hosts (Nodes) ---
    print("\n--- Phase 3: Building Graph from Flows ---")
    print("Extracting unique hosts (Nodes)...")
    
    if 'Source IP' not in df.columns or 'Destination IP' not in df.columns:
        print("⚠️ Columns 'Source IP' or 'Destination IP' not found.")
        return None

    src_ips = df['Source IP']
    dst_ips = df['Destination IP']
    unique_ips = pd.unique(pd.concat([src_ips, dst_ips]))
    num_nodes = len(unique_ips)
    print(f"Total Unique Nodes (IPs): {num_nodes}")
    
    print("Creating IP to ID mapping...")
    ip_map = pd.Series(index=unique_ips, data=np.arange(num_nodes))
    
    print("Mapping Source and Destination IPs to IDs...")
    src_ids = df['Source IP'].map(ip_map).values
    dst_ids = df['Destination IP'].map(ip_map).values
    
    print("Building Edge Index...")
    edge_index = torch.tensor([src_ids, dst_ids], dtype=torch.long)
    
    print("Extracting Flow Features (Edge Attributes)...")
    exclude_cols = ['Source IP', 'Destination IP', 'Label', 'Flow ID', 'Timestamp', 'SimillarHTTP']
    feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in [np.float64, np.int64]]
    print(f"Selected {len(feature_cols)} features for edges.")
    
    X_features = df[feature_cols].values
    print("Normalizing features...")
    scaler = StandardScaler()
    X_features = scaler.fit_transform(X_features)
    edge_attr = torch.tensor(X_features, dtype=torch.float)
    
    print("Extracting Labels...")
    edge_label = torch.tensor(df['Label'].values, dtype=torch.float)
    
    # --- Phase 4: Create Graph Data Object ---
    print("\n--- Phase 4: Create Graph Data Object (PyTorch Geometric) ---")
    
    # Set data.x to Node IDs (0 to num_nodes-1) so NeighborLoader can slice it
    x = torch.arange(num_nodes)
    
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=edge_label)
    data.num_nodes = num_nodes
    
    print(f"Graph Data Object created: {data}")

    # --- Phase 4.1: Train/Test Split ---
    print("\n--- Phase 4.1: Creating Train/Test Split for Edges ---")
    num_edges = data.num_edges
    train_ratio = 0.8
    num_train_edges = int(num_edges * train_ratio)
    
    perm = torch.randperm(num_edges)
    data.train_mask = perm[:num_train_edges]
    data.test_mask = perm[num_train_edges:]
    
    print(f"Total edges: {num_edges}")
    print(f"Training edges: {len(data.train_mask)}")
    print(f"Testing edges: {len(data.test_mask)}")
    
    return data, unique_ips, df

def flow_to_text(row):
    return (
        f"Flow from {row['Source IP']}:{row['Source Port']} "
        f"to {row['Destination IP']}:{row['Destination Port']} "
        f"Protocol={row['Protocol']}, Duration={row['Flow Duration']}, "
        f"FwdPkts={row['Total Fwd Packets']}, BwdPkts={row['Total Backward Packets']}. "
        f"Label={row['Label']}."
    )

def train_model(data, device, unique_ips, df):
    # --- Custom Subgraph Sampling (Fallback for NeighborLoader) ---
    # Since torch-sparse is hard to install on M1, we use random node sampling
    # to create induced subgraphs. This is similar to ClusterGCN/GraphSAINT.
    
    batch_size = 4096 # Number of nodes to sample per batch
    num_nodes = data.num_nodes

    # Initialize Model
    model = GAT_IDS(num_nodes=data.num_nodes, hidden=64, num_features=data.edge_attr.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    print(f"Starting training for 5 epochs (Node Batch Size: {batch_size})...")
    
    # Pre-move full graph topology to CPU (we slice it)
    # But for speed, if it fits in memory, we can keep it.
    # We'll slice on CPU to avoid OOM, then move batch to GPU.
    edge_index_cpu = data.edge_index.cpu()
    edge_attr_cpu = data.edge_attr.cpu()
    y_cpu = data.y.cpu()
    
    # Create an edge mask for training edges to filter subgraph
    # This is a bit slow to query for every edge.
    # Optimization: We only care about edges in the subgraph.
    # We can just check if the edge index is in the train_mask.
    # But train_mask is a list of indices.
    # Let's create a boolean mask for fast lookup
    train_bool_mask = torch.zeros(data.num_edges, dtype=torch.bool)
    train_bool_mask[data.train_mask.cpu()] = True
    
    test_bool_mask = torch.zeros(data.num_edges, dtype=torch.bool)
    test_bool_mask[data.test_mask.cpu()] = True

    for epoch in range(5):
        model.train()
        total_loss = 0
        steps = 0
        
        # Shuffle nodes
        perm = torch.randperm(num_nodes)
        
        # Iterate over node batches
        for i in range(0, num_nodes, batch_size):
            optimizer.zero_grad()
            
            batch_nodes = perm[i:i+batch_size]
            
            # 1. Extract Induced Subgraph (Edges between sampled nodes)
            # We use a simple mask approach
            # Find edges where BOTH src and dst are in batch_nodes
            # This is slow if done naively.
            # Faster: torch.isin (avail in newer torch) or set operations.
            # Since we don't have torch-sparse, we do a simple check.
            
            # Optimization: Map global node IDs to local 0..batch_size
            # But we need to find the edges first.
            # If the graph is sparse, iterating edges is slow (2.8M).
            # Iterating nodes is fast.
            # Without adjacency list, finding edges for nodes is hard.
            # We have edge_index.
            
            # Alternative: Random Edge Sampling (My previous attempt)
            # But we need to re-index nodes to 0..N to save memory in GAT.
            # Let's try Random Edge Sampling + Re-indexing.
            # 1. Sample 2048 random edges from train_mask.
            # 2. Get unique nodes in these edges.
            # 3. Re-index edges to 0..num_unique_nodes.
            # 4. Pass to model.
            
            # This is much faster and valid.
            
            # Sample random edges from TRAIN set
            batch_edge_indices = data.train_mask[torch.randint(0, len(data.train_mask), (2048,))]
            
            # Get the actual edges
            src = edge_index_cpu[0, batch_edge_indices]
            dst = edge_index_cpu[1, batch_edge_indices]
            
            # Get unique nodes involved
            unique_nodes, inverse_indices = torch.unique(torch.cat([src, dst]), return_inverse=True)
            
            # Re-indexed edges (0 to num_unique_nodes)
            # inverse_indices has shape [2 * 2048]
            # We split it back to src, dst
            new_src = inverse_indices[:2048]
            new_dst = inverse_indices[2048:]
            batch_edge_index = torch.stack([new_src, new_dst], dim=0)
            
            # Get features and labels
            batch_edge_attr = edge_attr_cpu[batch_edge_indices]
            batch_y = y_cpu[batch_edge_indices].long()
            
            # Move to GPU
            batch_edge_index = batch_edge_index.to(device)
            batch_edge_attr = batch_edge_attr.to(device)
            batch_y = batch_y.to(device)
            unique_nodes = unique_nodes.to(device) # These are global IDs for embedding lookup
            
            # Forward pass
            # Pass unique_nodes as 'x' (node IDs) to the model
            out = model(unique_nodes, batch_edge_index, batch_edge_attr)
            loss = F.cross_entropy(out, batch_y)

            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            steps += 1
            
            if steps % 100 == 0:
                 print(f"  Epoch {epoch} | Step {steps} | Loss: {loss.item():.4f}")
        
        # We did random sampling, so 'steps' is arbitrary. 
        # Let's just do 1000 steps per epoch?
        # Or iterate through the whole train_mask?
        # Let's do 1000 steps to simulate an epoch.
        if steps >= 1000:
            break

        print(f"Epoch {epoch} | Avg Loss: {total_loss/steps:.4f}")

    # --- Phase 5.4 & 6: Evaluation & Explanation ---
    print("\n--- Phase 5.4 & 6: Evaluation & XAI ---")
    model.eval()
    
    test_indices = data.test_mask
    all_preds = []
    all_labels = []
    all_probs = []
    
    # Batch the test set
    test_batch_size = 4096
    num_test_batches = (len(test_indices) + test_batch_size - 1) // test_batch_size
    
    print(f"Evaluating on {len(test_indices)} test edges...")
    
    with torch.no_grad():
        for i in range(num_test_batches):
            start_idx = i * test_batch_size
            end_idx = min((i + 1) * test_batch_size, len(test_indices))
            batch_indices = test_indices[start_idx:end_idx]
            
            src = edge_index_cpu[0, batch_indices]
            dst = edge_index_cpu[1, batch_indices]
            unique_nodes, inverse_indices = torch.unique(torch.cat([src, dst]), return_inverse=True)
            
            new_src = inverse_indices[:len(batch_indices)]
            new_dst = inverse_indices[len(batch_indices):]
            batch_edge_index = torch.stack([new_src, new_dst], dim=0)
            
            batch_edge_attr = edge_attr_cpu[batch_indices]
            batch_y = y_cpu[batch_indices].long()
            
            batch_edge_index = batch_edge_index.to(device)
            batch_edge_attr = batch_edge_attr.to(device)
            batch_y = batch_y.to(device)
            unique_nodes = unique_nodes.to(device)
            
            out = model(unique_nodes, batch_edge_index, batch_edge_attr)
            probs = F.softmax(out, dim=1)[:, 1] # Probability of Attack
            preds = out.argmax(dim=1)
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(batch_y.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    
    # --- Metrics ---
    print("\n--- Classification Report ---")
    print(classification_report(all_labels, all_preds, target_names=['Benign', 'Attack']))
    
    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix:\n", cm)
    
    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Benign', 'Attack'], yticklabels=['Benign', 'Attack'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    print("Saved confusion_matrix.png")
    
    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve.png')
    print("Saved roc_curve.png")

    # --- Phase 6: XAI (Graph Explainability) ---
    print("\n--- Phase 6: Graph Explainability (Attention Weights) ---")
    
    # We want to explain a batch of ATTACKS
    # Find indices of true attacks in test set
    attack_indices = np.where(all_labels == 1)[0]
    if len(attack_indices) > 0:
        # Take a sample of attacks to visualize
        sample_size = min(50, len(attack_indices))
        sample_attack_indices = attack_indices[:sample_size]
        
        # We need to reconstruct the batch for these specific edges to get attention
        # This is a bit tricky since we processed in batches.
        # Let's just grab a fresh batch containing these attacks.
        
        # Get original edge indices for these attacks
        # Note: all_labels corresponds to test_indices order
        target_edge_indices = test_indices[sample_attack_indices]
        
        src = edge_index_cpu[0, target_edge_indices]
        dst = edge_index_cpu[1, target_edge_indices]
        unique_nodes, inverse_indices = torch.unique(torch.cat([src, dst]), return_inverse=True)
        
        new_src = inverse_indices[:len(target_edge_indices)]
        new_dst = inverse_indices[len(target_edge_indices):]
        batch_edge_index = torch.stack([new_src, new_dst], dim=0)
        
        batch_edge_attr = edge_attr_cpu[target_edge_indices]
        
        batch_edge_index = batch_edge_index.to(device)
        batch_edge_attr = batch_edge_attr.to(device)
        unique_nodes = unique_nodes.to(device)
        
        # Forward pass with attention
        out, (att_edge_index, att_weights) = model(unique_nodes, batch_edge_index, batch_edge_attr, return_att=True)
        
        # att_weights shape: [num_edges, heads]
        # Average over heads
        att_scores = att_weights.mean(dim=1).detach().cpu().numpy()
        
        # Get top suspicious flows (highest attention)
        # Note: att_edge_index might include self-loops added by GATConv? 
        # GATConv adds self-loops by default.
        # Let's check shape.
        print(f"Attention Weights Shape: {att_scores.shape}")
        
        # If self-loops added, len(att_scores) > len(target_edge_indices)
        # We only care about the original edges.
        # Usually GATConv returns attention for ALL edges in edge_index (plus self-loops).
        # We can try to map back or just visualize the top ones.
        
        top_k = 10
        top_indices = np.argsort(att_scores)[-top_k:]
        
        print(f"\nTop {top_k} High-Attention Flows (Suspicious):")
        
        # Create a subgraph for visualization
        G_xai = nx.DiGraph()
        
        # Map local IDs back to global IPs for visualization
        # unique_nodes contains global IDs
        # We need the IP map from build_graph... but we don't have it here easily.
        # We passed 'data' which has num_nodes but not the IP strings.
        # We can just use Node IDs for now.
        
        for idx in top_indices:
            # att_edge_index is [2, num_edges_with_loops]
            u_local = att_edge_index[0, idx].item()
            v_local = att_edge_index[1, idx].item()
            score = att_scores[idx]
            
            u_global = unique_nodes[u_local].item()
            v_global = unique_nodes[v_local].item()
            
            # Map global ID back to IP
            src_ip = unique_ips[u_global]
            dst_ip = unique_ips[v_global]
            
            G_xai.add_edge(src_ip, dst_ip, weight=score)
            print(f"  Suspicious Flow: {src_ip} -> {dst_ip} | Attention Score: {score:.4f}")
            
        # Visualize
        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(G_xai, k=0.5) # k regulates distance
        edges = G_xai.edges()
        weights = [G_xai[u][v]['weight'] for u, v in edges]
        
        # Normalize weights for thickness
        weights = np.array(weights)
        weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-6) * 5 + 1
        
        nx.draw(G_xai, pos, with_labels=True, node_color='red', node_size=1500, font_size=8, width=weights, edge_color='black', arrowsize=20)
        plt.title(f"Top {top_k} Suspicious Flows (Graph Attention)")
        plt.savefig('xai_graph.png')
        print("Saved xai_graph.png with IP labels")
        
        # --- Phase 7: Save Flows for LLM Explanation ---
        print("\n--- Phase 7: Saving Suspicious Flows for LLM ---")
        suspicious_flows = []
        
        for idx in top_indices[:5]: # Save top 5
            original_edge_idx = target_edge_indices[idx]
            row = df.iloc[original_edge_idx.item()]
            
            flow_data = {
                "source_ip": row['Source IP'],
                "source_port": int(row['Source Port']),
                "dest_ip": row['Destination IP'],
                "dest_port": int(row['Destination Port']),
                "protocol": int(row['Protocol']),
                "duration": float(row['Flow Duration']),
                "fwd_pkts": int(row['Total Fwd Packets']),
                "bwd_pkts": int(row['Total Backward Packets']),
                "label": int(row['Label']),
                "attention_score": float(att_scores[idx]),
                "description": flow_to_text(row)
            }
            suspicious_flows.append(flow_data)
            
        with open("suspicious_flows.json", "w") as f:
            json.dump(suspicious_flows, f, indent=4)
        print("Saved suspicious_flows.json")
        
    else:
        print("No attacks found in test set sample to explain.")
        
    # Save Model Weights
    print("\n--- Saving Model Weights ---")
    torch.save(model.state_dict(), 'gat_ids_model.pth')
    print("Saved trained model weights to gat_ids_model.pth")
        
    return model



if __name__ == "__main__":
    device = check_gpu()
    data, unique_ips, df = build_graph()
    
    if data:
        train_model(data, device, unique_ips, df)
