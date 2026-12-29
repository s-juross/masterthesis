import torch
import torch.nn as nn
import copy
from torch.utils.data import Dataset, DataLoader
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GCNConv, GATConv, GINConv, global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.utils import to_dense_batch
import numpy as np
import random
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from rdkit import Chem
from rdkit.Chem.rdchem import BondType as BT
import matplotlib
import matplotlib.pyplot as plt
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from IPython.display import SVG, display
import seaborn as sns

# MolCLR-specific constants for atom types, chirality, bond types, and bond directions
ATOM_LIST = list(range(1, 119))
CHIRALITY_TO_INDEX = {
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED: 0,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW: 1,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW: 2,
}
BOND_TO_INDEX = {
    BT.SINGLE: 0,
    BT.DOUBLE: 1,
    BT.TRIPLE: 2,
    BT.AROMATIC: 3,
}
BONDDIR_TO_INDEX = {
    Chem.rdchem.BondDir.NONE: 0,
    Chem.rdchem.BondDir.ENDUPRIGHT: 1,
    Chem.rdchem.BondDir.ENDDOWNRIGHT: 2,
}

# ==========================================
# 1. Dataset & DataLoader
# ==========================================

class DrugResponseDataset(Dataset):
    def __init__(self, X_gen, X_ch, labels):
        self.X_genomic = torch.tensor(X_gen, dtype=torch.float32)
        self.X_chem = torch.tensor(X_ch if isinstance(X_ch, np.ndarray) else X_ch.values, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_genomic[idx], self.X_chem[idx], self.y[idx]

def make_loaders(X_gen_train, X_chem_train, y_train, 
                 X_gen_val, X_chem_val, y_val, 
                 X_gen_test, X_chem_test, y_test, 
                 batch_size=128, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        DrugResponseDataset(X_gen_train, X_chem_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=g,
    )
    val_loader = DataLoader(
        DrugResponseDataset(X_gen_val, X_chem_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        DrugResponseDataset(X_gen_test, X_chem_test, y_test),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader

def _make_activation(name: str) -> nn.Module:
    activations = {
        "relu": nn.ReLU,
        "elu": nn.ELU,
        "gelu": nn.GELU,
    }
    key = name.lower()
    if key not in activations:
        raise ValueError(
            f"Unsupported activation '{name}'. Choose from {list(activations.keys())}."
        )
    return activations[key]()

def _make_pool(name: str):
    pools = {
        "mean": global_mean_pool,
        "max": global_max_pool,
        "sum": global_add_pool,
        "add": global_add_pool,
    }
    key = name.lower()
    if key not in pools:
        raise ValueError(
            f"Unsupported pool '{name}'. Choose from ['mean', 'sum', 'max']."
        )
    return pools[key]

# ==========================================
# 2. Utils
# ==========================================
def smiles_to_graph(smiles: str) -> Data | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    nodes = []
    for atom in mol.GetAtoms():
        chirality = atom.GetChiralTag()
        if chirality not in CHIRALITY_TO_INDEX:
            raise ValueError(f"Nicht unterstützter MolCLR-Chiralitätstyp: {chirality}")

        # MolCLR verwendet nullbasierte Atomtyp-Indizes:
        # Atomnummer 1 -> Index 0, Atomnummer 118 -> Index 117.
        atom_type = ATOM_LIST.index(atom.GetAtomicNum())
        nodes.append([atom_type, CHIRALITY_TO_INDEX[chirality]])

    edge_indices = []
    edge_features = []
    for bond in mol.GetBonds():
        bond_type = bond.GetBondType()
        bond_direction = bond.GetBondDir()
        if bond_type not in BOND_TO_INDEX:
            raise ValueError(f"Nicht unterstützter MolCLR-Bindungstyp: {bond_type}")
        if bond_direction not in BONDDIR_TO_INDEX:
            raise ValueError(f"Nicht unterstützte MolCLR-Bindungsrichtung: {bond_direction}")

        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        encoded_edge = [BOND_TO_INDEX[bond_type], BONDDIR_TO_INDEX[bond_direction]]

        # MolCLR speichert jede Bindung in beide Richtungen.
        edge_indices.extend([[i, j], [j, i]])
        edge_features.extend([encoded_edge, encoded_edge])

    x = torch.tensor(nodes, dtype=torch.long)

    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 2), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

def weighted_mse_loss(pred, target):
    weights = 1.0 + 2.0 * torch.exp(-3.0 * target)
    loss = weights * (pred - target) ** 2
    return loss.mean()

def build_pyg_dataset(smiles_array, gen_array, y_array, cache=None, use_cache=True):
    dataset = []
    for i in range(len(smiles_array)):
        smiles = smiles_array[i]
        
        if use_cache and cache is not None:
            base_data = cache.get(smiles)
            if base_data is not None:
                data = base_data.clone()
            else:
                data = None
        else:
            data = smiles_to_graph(smiles)
            
        if data is not None:
            data.gene = torch.tensor(gen_array[i], dtype=torch.float32).unsqueeze(0)
            data.y_true = torch.tensor([y_array[i]], dtype=torch.float32)
            dataset.append(data)

    return dataset

def set_seed(seed: int):    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)  
    torch.use_deterministic_algorithms(True, warn_only=True)

def plot_attention_weights(model, test_loader, device, sample_idx=0):
    # load one batch
    batch = next(iter(test_loader))
    batch = batch.to(device)
    if not 0 <= sample_idx < batch.num_graphs:
        raise IndexError(
            f"sample_idx must be between 0 and {batch.num_graphs - 1}, "
            f"got {sample_idx}."
        )

    # evaluation mode
    model.eval()
    with torch.no_grad():
        #with torch.amp.autocast(device_type="cuda"): # Mixed Precision beibehalten
        with torch.no_grad():#.amp.autocast:device_type=device.type, enabled=True):
            # Pass the gene profile and the entire graph to the model
            _ = model(batch.gene, batch, save_attention=True)

    # extract attention weights
    if model.last_attn_weights is None:
        print("Error: Attention weights were not saved.")
        return

    attn_dict = model.last_attn_weights
    num_atoms = int(batch.ptr[sample_idx + 1] - batch.ptr[sample_idx])
    gene_to_drug_attn = attn_dict["gene_to_drug"][sample_idx, :, :num_atoms]
    drug_to_gene_attn = attn_dict["drug_to_gene"][sample_idx, :num_atoms, :]

    for name, attn in [
        ("Gene -> Drug", gene_to_drug_attn),
        ("Drug -> Gene", drug_to_gene_attn),
    ]:
        print(f"\n{name}")
        print("Shape:", attn.shape)
        print("Min:", np.nanmin(attn))
        print("Max:", np.nanmax(attn))
        print("Mean:", np.nanmean(attn))
        print("NaNs:", np.isnan(attn).sum())
        print("Sum per query (first 5):",
            np.sum(attn, axis=-1)[:5])

    # 4. Heatmaps generieren
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Gene-to-Drug
    sns.heatmap(gene_to_drug_attn, annot=False, cmap="Blues", ax=axes[0])
    axes[0].set_title(f"Gene-to-Drug Attention (Sample {sample_idx})")
    axes[0].set_xlabel("Drug Tokens (Atoms in the Molecule)")
    axes[0].set_ylabel("Gene Tokens (Queries)")

    # Drug-to-Gene
    sns.heatmap(drug_to_gene_attn, annot=False, cmap="Oranges", ax=axes[1])
    axes[1].set_title(f"Drug-to-Gene Attention (Sample {sample_idx})")
    axes[1].set_xlabel("Gene Tokens (Keys)")
    axes[1].set_ylabel("Active Ingredient Tokens (Queries – Atoms in the Molecule)")

    plt.tight_layout()
    plt.show()

def visualize_atom_attention(mol_smiles, gene_to_drug_attn, num_real_atoms):
    """
    Overlays cross-attention weights onto the 2D chemical structure of a molecule.
    """
    # Create RDKit molecule and compute 2D coordinates for drawing
    mol = Chem.MolFromSmiles(mol_smiles)
    if mol is None:
        print("Invalid SMILES string.")
        return
    rdDepictor.Compute2DCoords(mol)

    # Aggregate attention weights for the atoms
    # gene_to_drug_attn shape is (Num_Gene_Tokens, Max_Atoms_in_Batch)
    # We average across all gene tokens (axis=0) to get the global importance of each atom
    atom_attention = gene_to_drug_attn.mean(axis=0)

    # Slice the array to remove padding (keep only the real atoms of this specific molecule)
    real_atom_attention = atom_attention[:num_real_atoms]

    # Normalize the attention weights to a range of [0, 1] for coloring
    min_val = real_atom_attention.min()
    max_val = real_atom_attention.max()
    if max_val > min_val:
        normalized_attn = (real_atom_attention - min_val) / (max_val - min_val)
    else:
        normalized_attn = np.zeros_like(real_atom_attention)

    # Map normalized weights to colors using matplotlib's 'Blues' colormap
    cmap = matplotlib.colormaps.get_cmap('Blues')
    highlight_atoms = []
    highlight_colors = {}

    # We only highlight atoms that have at least 10% relative importance to keep the plot clean
    importance_threshold = 0.10

    for atom_idx, weight in enumerate(normalized_attn):
        if weight > importance_threshold:
            highlight_atoms.append(atom_idx)
            # cmap returns an RGBA tuple, but RDKit expects RGB tuples (R, G, B) between 0 and 1
            rgba = cmap(weight)
            highlight_colors[atom_idx] = tuple(rgba[:3])

    # Draw the molecule with RDKit
    # Increase the canvas size for better resolution
    drawer = rdMolDraw2D.MolDraw2DSVG(500, 500)

    # Optional: Customize drawing options (e.g., continuous drawing, no atom indices)
    opts = drawer.drawOptions()
    opts.clearBackground = False

    drawer.DrawMolecule(
        mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=highlight_colors
    )
    drawer.FinishDrawing()

    # Display the SVG image directly in the Jupyter Notebook
    svg_text = drawer.GetDrawingText()
    display(SVG(svg_text))

def evaluate_attention_diversity(model, test_loader, device, num_samples_to_plot=4):
    model.eval()
    all_gene_to_drug = []
    all_drug_to_gene = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)

            with torch.amp.autocast(device_type=device.type, enabled=False):
                _ = model(batch.gene, batch, save_attention=True)
            all_gene_to_drug.append(model.last_attn_weights["gene_to_drug"])
            all_drug_to_gene.append(model.last_attn_weights["drug_to_gene"])

    # Shape: (N_total_samples, Num_Query_Tokens, Num_Key_Tokens)
    g2d = np.concatenate(all_gene_to_drug, axis=0)
    d2g = np.concatenate(all_drug_to_gene, axis=0)

    print(f"Samples analyzed in the test set: {len(g2d)}")

    # 2. Statistische Auswertung: Standardabweichung über alle Samples
    std_g2d = np.std(g2d, axis=0)
    std_d2g = np.std(d2g, axis=0)

    # Calculate pairwise correlations between different samples
    # Flat vectors per sample for Gene-to-Drug:
    flat_g2d = g2d.reshape(len(g2d), -1)
    sample_corr = np.corrcoef(flat_g2d[:100]) # Erste 100 Samples
    avg_corr = np.mean(sample_corr[np.triu_indices_from(sample_corr, k=1)])

    print(f"Moderate correlation between samples: {avg_corr:.4f}")
    print(f"Number of gene tokens: {len(all_gene_to_drug)}")
    print(f"Number of drug tokens: {len(all_drug_to_gene)}")
    print(f"Maximum standard deviation (gene-to-drug): {std_g2d.max():.4f}")
    print(f"Maximum standard deviation (drug-to-gene): {std_d2g.max():.4f}")

    # Variance Heat Map (Where exactly are changes occurring?)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    sns.heatmap(std_g2d, annot=False, fmt=".3f", cmap="magma", ax=axes[0])
    axes[0].set_title("Standard Deviation Across the Test Set (Gene -> Drug)")
    axes[0].set_xlabel("Drug Tokens (Keys)")
    axes[0].set_ylabel("Gene Tokens (Queries)")

    sns.heatmap(std_d2g, annot=False, fmt=".3f", cmap="magma", ax=axes[1])
    axes[1].set_title("Standard Deviation Across the Test Set (Drug -> Gene)")
    axes[1].set_xlabel("Gene Tokens (Keys)")
    axes[1].set_ylabel("Drug Tokens (Queries)")
    plt.tight_layout()
    plt.show()

    # 4. Direct visual comparison of N random examples (gene-to-drug)
    fig, axes = plt.subplots(1, num_samples_to_plot, figsize=(4 * num_samples_to_plot, 3.5))
    indices = np.random.choice(len(g2d), size=num_samples_to_plot, replace=False)

    for i, idx in enumerate(indices):
        vmax = np.percentile(g2d, 99)
        sns.heatmap(
            g2d[idx],
            cmap="Blues",
            vmin=0,
            vmax=vmax,
            annot=False,
            ax=axes[i],
            cbar=False
        )
        axes[i].set_title(f"Sample {idx}")
        axes[i].set_xlabel("Drug Tokens")
        if i == 0:
            axes[i].set_ylabel("Gene Tokens")

    plt.suptitle("Gene-to-Drug Attention for Various Test Samples", y=1.05, fontsize=14)
    plt.tight_layout()
    plt.show()

def check_index_range(name, values, min_value, max_value):
    if values.numel() == 0:
        return

    actual_min = values.min().item()
    actual_max = values.max().item()

    if actual_min < min_value or actual_max > max_value:
        raise ValueError(
            f"{name} outside the permitted area "
            f"[{min_value}, {max_value}]: "
            f"found [{actual_min}, {actual_max}]"
        )

@torch.no_grad()
def add_gnn_embeddings_to_df(df, model, device, batch_size=64):
    """
    Calculates the graph embedding once for each unique SMILES
    and appends the columns 'GNN_0' ... 'GNN_d' to a copy of df.
    """
    model = model.to(device).eval()
    
    unique_smiles = df['SMILES'].dropna().unique()
    graphs = []
    valid_smiles = []
    failed_smiles = []
    
    for s in unique_smiles:
        g = smiles_to_graph(s)
        if g is not None:
            graphs.append(g)
            valid_smiles.append(s)
        else:
            failed_smiles.append(s)
            
    if failed_smiles:
        print(f"Warning: {len(failed_smiles)} SMILES could not be converted to graphs.")
    
    # In Batches through the GNN
    loader = PyGDataLoader(graphs, batch_size=batch_size, shuffle=False)
    all_embs = []
    
    for batch in loader:
        batch = batch.to(device)
        _, h_graph = model(batch)
        all_embs.append(h_graph.cpu().numpy())
        
    emb_matrix = np.vstack(all_embs).astype(np.float32)
    emb_cols = [f'GNN_{i}' for i in range(emb_matrix.shape[1])]
    
    # Map back to the complete DataFrame using SMILES
    emb_lookup = pd.DataFrame(emb_matrix, columns=emb_cols)
    emb_lookup['SMILES'] = valid_smiles
    
    df_clean = df.drop(columns=[c for c in df.columns if c.startswith('GNN_')], errors='ignore')
    df_merged = df_clean.merge(emb_lookup, on='SMILES', how='inner')
    
    print(f"Embeddings created: {emb_matrix.shape[1]} dimensions for {len(valid_smiles)} unique active ingredients.")
    return df_merged

def train_gnn_5fold(
    df,
    name,
    encoder_fn,
    lr=1e-3,
    epochs=80,
    batch_size=64,
    patience=10,
    split_mode='drug',
    weight_decay=1e-5,
    dropout=0.1,
    seed=42,
    device=None,
    target_column='LN_IC50',
    evaluate_test=True,
):
    """
    Train a GNN with grouped 5-fold validation and a held-out test split.

    split_mode='drug' groups rows by SMILES; split_mode='cell' groups rows
    by ModelID. The test split is kept separate from all validation folds.
    """
    if device is None:
        device = torch.device(
            'cuda' if torch.cuda.is_available()
            else 'mps' if torch.backends.mps.is_available()
            else 'cpu'
        )

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    graph_cache = {
        smiles: graph
        for smiles in df['SMILES'].dropna().unique()
        if (graph := smiles_to_graph(smiles)) is not None
    }

    if split_mode == 'drug':
        group_col = 'SMILES'
    elif split_mode == 'cell':
        group_col = 'ModelID'
    else:
        raise ValueError("split_mode must be 'drug' or 'cell'.")

    required_columns = {'SMILES', group_col, target_column}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df_sub = df[
        df['SMILES'].isin(graph_cache)
        & df[group_col].notna()
        & df[target_column].notna()
    ].reset_index(drop=True)

    gene_cols = list(df_sub.filter(regex=r'.* \(.*\)').columns)
    if not gene_cols:
        raise ValueError(
            "No genomics columns matching the pattern '.* \\(.*\\)' were found."
        )

    X_tab = df_sub[gene_cols].values.astype(np.float32)
    y = df_sub[target_column].values.astype(np.float32)
    graphs = [graph_cache[smiles] for smiles in df_sub['SMILES']]
    groups = df_sub[group_col].values

    group_means = (
        pd.DataFrame({'group_id': groups, 'target_val': y})
        .groupby('group_id', sort=False)['target_val']
        .mean()
        .reset_index()
    )
    group_means['mean_bin'] = pd.qcut(
        group_means['target_val'],
        q=5,
        labels=False,
        duplicates='drop',
    )

    skf_test = StratifiedKFold(
        n_splits=10,
        shuffle=True,
        random_state=seed,
    )
    train_val_grp_idx, test_grp_idx = next(
        skf_test.split(
            group_means['group_id'],
            group_means['mean_bin'],
        )
    )

    test_groups = group_means.iloc[test_grp_idx]['group_id'].values
    group_means_train_val = (
        group_means.iloc[train_val_grp_idx].reset_index(drop=True)
    )

    test_idx = np.where(np.isin(groups, test_groups))[0]
    train_val_idx = np.where(
        np.isin(groups, group_means_train_val['group_id'].values)
    )[0]

    def collate(batch):
        return (
            Batch.from_data_list([item[0] for item in batch]),
            torch.stack([item[1] for item in batch]),
            torch.stack([item[2] for item in batch]),
        )

    def get_loader(indices, X_scaled, shuffle=False, generator=None):
        dataset = [
            (
                graphs[i],
                torch.tensor(X_scaled[k]),
                torch.tensor(y[i]),
            )
            for k, i in enumerate(indices)
        ]
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            drop_last=shuffle,
            generator=generator,
        )

    def predict(model, loader):
        model.eval()
        predictions = []
        with torch.no_grad():
            for graph_batch, X_batch, _ in loader:
                prediction = model(
                    graph_batch.to(device),
                    X_batch.to(device),
                )
                predictions.append(prediction.cpu())
        return torch.cat(predictions).numpy()

    skf = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )
    fold_results = []
    best_epochs = []

    for fold, (train_fold_idx, val_fold_idx) in enumerate(
        skf.split(
            group_means_train_val['group_id'],
            group_means_train_val['mean_bin'],
        ),
        start=1,
    ):
        train_groups = (
            group_means_train_val.iloc[train_fold_idx]['group_id'].values
        )
        val_groups = (
            group_means_train_val.iloc[val_fold_idx]['group_id'].values
        )
        train_idx = np.where(np.isin(groups, train_groups))[0]
        val_idx = np.where(np.isin(groups, val_groups))[0]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_tab[train_idx])
        X_val_scaled = scaler.transform(X_tab[val_idx])

        generator = torch.Generator().manual_seed(seed + fold)
        train_loader = get_loader(
            train_idx,
            X_train_scaled,
            shuffle=True,
            generator=generator,
        )
        val_loader = get_loader(val_idx, X_val_scaled)

        model = MultimodalEarlyFusionNet(
            encoder_fn(),
            genomics_dim=X_tab.shape[1],
            dropout=dropout,
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        loss_fn = nn.MSELoss()

        best_loss = float('inf')
        best_state = None
        best_epoch = 0
        wait = 0

        for epoch in range(1, epochs + 1):
            model.train()
            for graph_batch, X_batch, target in train_loader:
                optimizer.zero_grad()
                prediction = model(
                    graph_batch.to(device),
                    X_batch.to(device),
                )
                loss = loss_fn(prediction, target.to(device))
                loss.backward()
                optimizer.step()

            val_predictions = predict(model, val_loader)
            val_loss = mean_squared_error(y[val_idx], val_predictions)

            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        if best_state is None:
            raise RuntimeError(
                f"No validation improvement was recorded in fold {fold}."
            )

        model.load_state_dict(best_state)
        val_predictions = predict(model, val_loader)
        validation_mse = mean_squared_error(
            y[val_idx],
            val_predictions,
        )

        fold_results.append({
            'fold': fold,
            'validation_mse': validation_mse,
            'validation_rmse': np.sqrt(validation_mse),
            'validation_r2': r2_score(
                y[val_idx],
                val_predictions,
            ),
            'best_epoch': best_epoch,
        })
        best_epochs.append(best_epoch)
        print(
            f"{name} - Fold {fold}: "
            f"MSE={validation_mse:.4f}, "
            f"R²={fold_results[-1]['validation_r2']:.4f}"
        )

    fold_df = pd.DataFrame(fold_results)

    final_epochs = max(1, int(round(np.mean(best_epochs))))
    test_metrics = None

    if evaluate_test:
        print(f"\nEvaluating on the held-out test set ({len(test_idx)} samples)...")
        scaler = StandardScaler()
        X_train_val_scaled = scaler.fit_transform(X_tab[train_val_idx])
        final_generator = torch.Generator().manual_seed(seed)
        train_val_loader = get_loader(
            train_val_idx,
            X_train_val_scaled,
            shuffle=True,
            generator=final_generator,
        )
        test_loader = get_loader(
            test_idx,
            scaler.transform(X_tab[test_idx]),
        )

        final_model = MultimodalEarlyFusionNet(
            encoder_fn(),
            genomics_dim=X_tab.shape[1],
            dropout=dropout,
        ).to(device)
        optimizer = torch.optim.Adam(
            final_model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        loss_fn = nn.MSELoss()

        for _ in range(final_epochs):
            final_model.train()
            for graph_batch, X_batch, target in train_val_loader:
                optimizer.zero_grad()
                prediction = final_model(
                    graph_batch.to(device),
                    X_batch.to(device),
                )
                loss = loss_fn(prediction, target.to(device))
                loss.backward()
                optimizer.step()

        test_predictions = predict(final_model, test_loader)
        test_metrics = {
            'test_r2': r2_score(y[test_idx], test_predictions),
            'test_rmse': np.sqrt(
                mean_squared_error(y[test_idx], test_predictions)
            ),
        }

    return {
        'fold_results': fold_df,
        'cv_mean': fold_df[
            ['validation_mse', 'validation_rmse', 'validation_r2']
        ].mean(),
        'cv_std': fold_df[
            ['validation_mse', 'validation_rmse', 'validation_r2']
        ].std(),
        'test_metrics': test_metrics,
        'final_epochs': final_epochs,
    }

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0, path='best_model.pth'):
        """
        patience (int): Wie viele Epochen ohne Verbesserung gewartet wird.
        min_delta (float): Minimale Änderung, die als Verbesserung zählt.
        path (str): Pfad, unter dem das beste Modell gespeichert wird.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.path = path
        self.counter = 0
        self.best_loss = np.inf
        self.early_stop = False

    def __call__(self, val_loss, model):
        # Prüfen, ob der aktuelle Loss signifikant besser ist als der bisher beste
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            # Speichere die Gewichte des besten Modells
            torch.save(model.state_dict(), self.path)
        else:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True

# ==========================================
# 3. Models
# ==========================================
class ModularTokenEncoder(nn.Module):
    """Encodes disjoint subsets of feature columns into separate functional tokens efficiently."""
    def __init__(self, feature_subsets_indices, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.num_tokens = len(feature_subsets_indices)
        for i, idx in enumerate(feature_subsets_indices):
            self.register_buffer(f'idx_{i}', torch.as_tensor(idx, dtype=torch.long))

        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(idx), hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            for idx in feature_subsets_indices
        ])

    def forward(self, x):
        token_list = []
        for i, proj in enumerate(self.projections):
            idx = getattr(self, f'idx_{i}')
            sub_x = x[:, idx]
            token_list.append(proj(sub_x))
        return torch.stack(token_list, dim=1)
class CategoricalAtomEncoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.atom_type_embedding = nn.Embedding(len(ATOM_LIST), hidden_dim)
        self.chirality_embedding = nn.Embedding(len(CHIRALITY_TO_INDEX), hidden_dim)

    def forward(self, x):
        if x.ndim != 2 or x.size(1) != 2:
            raise ValueError(
                f"Expected atom features with shape [num_atoms, 2], got {tuple(x.shape)}"
            )

        atom_type = x[:, 0].long()
        chirality = x[:, 1].long()
        return self.atom_type_embedding(atom_type) + self.chirality_embedding(chirality)

class GCNDrugEncoder(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        dropout: float = 0.1,
        pool: str = "mean",
        activation: str = "ReLU",
    ):
        super().__init__()
        if node_feature_dim != 2:
            raise ValueError(f"Expected 2 categorical atom features, got {node_feature_dim}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.atom_encoder = CategoricalAtomEncoder(hidden_dim)

        self.convs = nn.ModuleList()
        self.acts = nn.ModuleList()
        for i in range(num_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            if i < num_layers - 1:
                self.acts.append(_make_activation(activation))

        self.dropout = nn.Dropout(dropout)
        self.pool = _make_pool(pool)

    def forward(self, data):
        x, edge_index = self.atom_encoder(data.x), data.edge_index
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = self.acts[i](x)
                x = self.dropout(x)

        h_node = x
        h_graph = self.pool(h_node, data.batch)
        return h_node, h_graph
class GATDrugEncoder(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        dropout: float = 0.1,
        heads: int = 2,
        pool: str = "mean",
        activation: str = "ReLU",
        edge_dim: int = 2,
    ):
        super().__init__()
        if node_feature_dim != 2:
            raise ValueError(f"Expected 2 categorical atom features, got {node_feature_dim}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if heads < 1:
            raise ValueError(f"heads must be >= 1, got {heads}")
        if num_layers > 1 and hidden_dim % heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads}) "
                f"when num_layers > 1."
            )

        self.atom_encoder = CategoricalAtomEncoder(hidden_dim)
        out_channels = hidden_dim // heads

        self.convs = nn.ModuleList()
        self.acts = nn.ModuleList()
        for i in range(num_layers):
            if i < num_layers - 1:
                # Hidden layers: concat=True -> out_channels * heads == hidden_dim
                self.convs.append(
                    GATConv(
                        hidden_dim,
                        out_channels,
                        heads=heads,
                        dropout=dropout,
                        edge_dim=edge_dim,
                    )
                )
                self.acts.append(_make_activation(activation))
            else:
                # Final layer: average multi-head outputs (concat=False) -> hidden_dim
                self.convs.append(
                    GATConv(
                        hidden_dim,
                        hidden_dim,
                        heads=heads,
                        concat=False,
                        dropout=dropout,
                        edge_dim=edge_dim,
                    )
                )

        self.dropout = nn.Dropout(dropout)
        self.pool = _make_pool(pool)

    def forward(self, data):
        x, edge_index = self.atom_encoder(data.x), data.edge_index
        edge_attr = data.edge_attr.float()
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_attr=edge_attr)
            if i < len(self.convs) - 1:
                x = self.acts[i](x)
                x = self.dropout(x)

        h_node = x
        h_graph = self.pool(h_node, data.batch)
        return h_node, h_graph
class GINDrugEncoder(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        dropout: float = 0.1,
        pool: str = "mean",
        activation: str = "ReLU",
    ):
        super().__init__()
        if node_feature_dim != 2:
            raise ValueError(f"Expected 2 categorical atom features, got {node_feature_dim}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.atom_encoder = CategoricalAtomEncoder(hidden_dim)

        self.convs = nn.ModuleList()
        self.acts = nn.ModuleList()
        for i in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                _make_activation(activation),
                nn.Linear(hidden_dim, hidden_dim),
            )
            # train_eps=True allows the model to learn the central node weighting (epsilon)
            self.convs.append(GINConv(mlp, train_eps=True))
            if i < num_layers - 1:
                self.acts.append(_make_activation(activation))

        self.dropout = nn.Dropout(dropout)

        pool_key = pool.lower()
        self.pool = _make_pool(pool_key)

    def forward(self, data):
        x, edge_index = self.atom_encoder(data.x), data.edge_index
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = self.acts[i](x)
                x = self.dropout(x)

        h_node = x
        h_graph = self.pool(h_node, data.batch)
        return h_node, h_graph

class GroundedCrossAttentionModel(nn.Module):
    def __init__(self, gene_token_indices, hidden_dim=64, num_heads=4, dropout=0.1, gnn_type="GCN", node_feature_dim=2, molclr_backbone=None, freeze_molclr=True):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.use_molclr = molclr_backbone is not None

        self.gene_encoder = ModularTokenEncoder(gene_token_indices, hidden_dim, dropout)

        if self.use_molclr:
            print("Using pre-trained MolCLR backbone for drug encoding.")
            self.drug_encoder = molclr_backbone
            # linear version
            #self.molclr_proj = nn.Linear(300, hidden_dim)
            # this is the nonlinear version
            self.molclr_proj = nn.Sequential(
                nn.Linear(300, hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim * 2, hidden_dim))

            if freeze_molclr:
                print("Freezing MolCLR backbone parameters.")
                for param in self.drug_encoder.parameters():
                    param.requires_grad = False
        else:
            if gnn_type == "GCN":
                self.drug_encoder = GCNDrugEncoder(node_feature_dim=node_feature_dim, hidden_dim=hidden_dim, dropout=dropout)
            elif gnn_type == "GAT":
                self.drug_encoder = GATDrugEncoder(node_feature_dim=node_feature_dim, hidden_dim=hidden_dim, dropout=dropout)
            elif gnn_type == "GIN":
                self.drug_encoder = GINDrugEncoder(node_feature_dim=node_feature_dim, hidden_dim=hidden_dim, dropout=dropout)
            else:
                raise ValueError(f"Unknown GNN-Typ: {gnn_type}")

        self.cross_attn_gene_to_drug = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.cross_attn_drug_to_gene = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm_gene = nn.LayerNorm(hidden_dim)
        self.norm_drug = nn.LayerNorm(hidden_dim)

        self.attention_pool_gene = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.attention_pool_drug = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
            #nn.Sigmoid() # only with MinMax Scaler
        )

        self.last_attn_weights = None

    #https://www.geeksforgeeks.org/deep-learning/understanding-the-forward-function-output-in-pytorch/
    def forward(self, x_gene, drug_batch, save_attention=False):
        gene_tokens = self.gene_encoder(x_gene)

        if self.use_molclr:
            # preprocessing
            drug_batch.x = drug_batch.x.long() # Convert Atomic Features to Indices
            drug_batch.edge_attr = drug_batch.edge_attr.long() # Convert Bond Features to Indices
            check_index_range("Atomic Type", drug_batch.x[:, 0], 0, 118)
            check_index_range("Chirality", drug_batch.x[:, 1], 0, 2)
            check_index_range("Binding Type", drug_batch.edge_attr[:, 0], 0, 3)
            check_index_range("Binding Direction", drug_batch.edge_attr[:, 1], 0, 2)
            #drug_batch.x[:, 0] = torch.clamp(drug_batch.x[:, 0], min=0, max=118) # hier könnte Fehler entstehen, weil ich einfach so die Grenzen setze. 
            #drug_batch.x[:, 1] = torch.clamp(drug_batch.x[:, 1], min=0, max=2)
            #drug_batch.edge_attr[:, 0] = torch.clamp(drug_batch.edge_attr[:, 0], min=0, max=3)
            #drug_batch.edge_attr[:, 1] = torch.clamp(drug_batch.edge_attr[:, 1], min=0, max=2)
            x_drug_nodes, _ = self.drug_encoder(drug_batch)
            x_drug_nodes = self.molclr_proj(x_drug_nodes)
        
        else:
            x_drug_nodes, _ = self.drug_encoder(drug_batch)


    import torch

class MultimodalEarlyFusionNet(nn.Module):
    """
    End-to-End Early Fusion Network:
    - drug_encoder: GNN (GCN, GIN, GAT, or MolCLR) -> returns (h_node, h_graph)
    - genomics_encoder: MLP for gene expression (+ pharmacophores, if applicable)
    - fusion_head: Trainable regression head (replaces Random Forest / ElasticNet)
    """
    def __init__(
        self,
        drug_encoder: nn.Module,
        genomics_dim: int,
        drug_dim: int = 128,
        cell_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.drug_encoder = drug_encoder

        # Genomics branch: compresses the gene features to the same scale as the GNN
        self.genomics_encoder = nn.Sequential(
            nn.Linear(genomics_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, cell_dim),
            nn.BatchNorm1d(cell_dim),
            nn.ReLU(),
        )

        # Early-Fusion-Head: combines [h_drug, h_cell] and predicts LN_IC50
        self.fusion_head = nn.Sequential(
            nn.Linear(drug_dim + cell_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, graph_batch, genomics_x):
        _, h_drug = self.drug_encoder(graph_batch)

        h_cell = self.genomics_encoder(genomics_x.float())

        fused = torch.cat([h_drug, h_cell], dim=1)

        pred = self.fusion_head(fused).squeeze(-1)
        return pred

        drug_tokens, valid_mask = to_dense_batch(x_drug_nodes, drug_batch.batch)
        padding_mask = ~valid_mask

        # cross attention
        gene_attn_out, gene_attn_weights = self.cross_attn_gene_to_drug(
            query=gene_tokens, key=drug_tokens, value=drug_tokens,
            key_padding_mask=padding_mask)
        
        drug_attn_out, drug_attn_weights = self.cross_attn_drug_to_gene(
            query=drug_tokens, key=gene_tokens, value=gene_tokens)

        if save_attention:
            self.last_attn_weights = {
                'gene_to_drug': gene_attn_weights.detach().cpu().numpy(),
                'drug_to_gene': drug_attn_weights.detach().cpu().numpy()
            }

        gene_context = self.norm_gene(gene_tokens + gene_attn_out) # residual connection
        drug_context = self.norm_drug(drug_tokens + drug_attn_out)

        #gene_pooled = gene_context.mean(dim=1) # global average pooling
        #num_real_atoms = valid_mask.sum(dim=1, keepdim=True).clamp(min=1)
        #drug_pooled = (drug_context * valid_mask.unsqueeze(-1)).sum(dim=1) / num_real_atoms

        # weighted sum for pooling
        gene_scores = self.attention_pool_gene(gene_context)
        gene_weights = torch.softmax(gene_scores, dim=1)
        gene_pooled = (gene_context * gene_weights).sum(dim=1)

        drug_scores = self.attention_pool_drug(drug_context) # Shape [Batch, Max_Atoms, 1]
        drug_scores = drug_scores.masked_fill(padding_mask.unsqueeze(-1), -1e9)
        drug_weights = torch.softmax(drug_scores, dim=1)
        drug_pooled = (drug_context * drug_weights).sum(dim=1)
        
        fused = torch.cat([gene_pooled, drug_pooled], dim=1)

        return self.regressor(fused).squeeze(-1)
