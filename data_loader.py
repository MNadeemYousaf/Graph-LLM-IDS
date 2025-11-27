import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.datasets import fetch_kddcup99
from sklearn.preprocessing import StandardScaler, LabelEncoder
import numpy as np

def load_kdd_graph(subset_percent=0.1):
    """
    Loads KDD Cup 99 dataset and converts it into a PyG Data object (Graph).
    
    Nodes: Source and Destination IPs (Simulated since KDD doesn't have real IPs)
    Edges: Network Flows
    Edge Features: Flow attributes (duration, bytes, etc.)
    """
    print(f"Loading KDD Cup 99 dataset ({subset_percent*100}% subset)...")
    kdd_data = fetch_kddcup99(percent10=(subset_percent==0.1))
    
    feature_names = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
        'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins',
        'logged_in', 'num_compromised', 'root_shell', 'su_attempted',
        'num_root', 'num_file_creations', 'num_shells', 'num_access_files',
        'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count',
        'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',
        'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
        'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
        'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
        'dst_host_serror_rate', 'dst_host_srv_serror_rate',
        'dst_host_rerror_rate', 'dst_host_srv_rerror_rate'
    ]
    
    df = pd.DataFrame(kdd_data.data, columns=feature_names)
    df['label'] = kdd_data.target
    df['label'] = df['label'].apply(lambda x: x.decode('utf-8').replace('.', ''))
    
    # Preprocessing
    # Convert numeric columns
    for col in df.columns:
        if col != 'label' and col not in ['protocol_type', 'service', 'flag']:
             df[col] = pd.to_numeric(df[col], errors='coerce')
             
    # Encode categorical features
    encoders = {}
    for col in ['protocol_type', 'service', 'flag']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        
    # Encode labels (Binary: Normal=0, Attack=1)
    df['binary_label'] = df['label'].apply(lambda x: 0 if x == 'normal' else 1)
    
    # --- Graph Construction ---
    # KDD Cup 99 DOES NOT have IP addresses. We need to simulate a graph structure.
    # Assumption: 'count' and 'srv_count' imply connections to the same host/service.
    # To make a meaningful graph, we can treat each ROW as an EDGE between hypothetical nodes.
    # But without IPs, we can't build a true topology.
    
    # ALTERNATIVE: Construct a "Feature Similarity Graph" or "k-NN Graph".
    # OR: Simulate IPs based on 'dst_host_count' groupings? No, that's risky.
    
    # Let's use a k-NN Graph approach where nodes are flows and edges connect similar flows?
    # NO, the user requested "IP-Node, Flow-Edge".
    # Since KDD lacks IPs, we must generate synthetic IPs or use a different dataset.
    # Given the constraint to use KDD, I will generate SYNTHETIC IPs to demonstrate the architecture.
    
    print("Generating synthetic IP addresses for graph construction...")
    # We'll assign Source IPs randomly from a pool and Destination IPs based on 'service' to simulate server clusters.
    num_src_ips = 1000
    num_dst_ips = 100 # Fewer destinations (servers)
    
    np.random.seed(42)
    df['src_ip'] = np.random.randint(0, num_src_ips, size=len(df))
    # Dst IP correlated with service (e.g., HTTP goes to web servers)
    df['dst_ip'] = df['service'].apply(lambda x: (x % num_dst_ips) + num_src_ips) 
    
    # Create Edge Index
    # Source Nodes -> Destination Nodes
    src_nodes = torch.tensor(df['src_ip'].values, dtype=torch.long)
    dst_nodes = torch.tensor(df['dst_ip'].values, dtype=torch.long)
    edge_index = torch.stack([src_nodes, dst_nodes], dim=0)
    
    # Edge Features (The actual flow data)
    # Drop non-feature columns
    feature_cols = [c for c in df.columns if c not in ['label', 'binary_label', 'src_ip', 'dst_ip']]
    edge_features = torch.tensor(df[feature_cols].values, dtype=torch.float)
    
    # Labels (Edge Labels)
    edge_labels = torch.tensor(df['binary_label'].values, dtype=torch.float)
    
    # Node Features (Identity or aggregated stats)
    # For now, initialize node features as ones (or random embedding)
    num_total_nodes = num_src_ips + num_dst_ips
    node_features = torch.eye(num_total_nodes) # One-hot encoding of node ID (simple)
    # Or better: random embeddings
    node_features = torch.randn((num_total_nodes, 64)) 
    
    data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_features, y=edge_labels)
    
    return data
