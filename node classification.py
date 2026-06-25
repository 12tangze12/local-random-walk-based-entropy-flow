import torch
import torch.nn.functional as F
from torch_geometric.transforms import NormalizeFeatures
import torch.nn as nn
import optuna
from torch_geometric.datasets import Planetoid, WikipediaNetwork, Actor, Coauthor, Amazon, WebKB


class EdgeRNN(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=32, output_dim=1, num_layers=1):
        super(EdgeRNN, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.score_head = nn.Sequential(nn.Linear(hidden_dim, output_dim),nn.Sigmoid())

    def forward(self, edge_kw_seq):
        out, _ = self.lstm(edge_kw_seq)
        last_hidden = out[:, -1, :]
        importance_scores = self.score_head(last_hidden).squeeze(-1)
        return importance_scores


class CurvatureWeightedMessagePassing(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CurvatureWeightedMessagePassing, self).__init__()
        self.linear = nn.Linear(in_channels, out_channels)

    def forward(self, x, edges_with_attributes, edge_importance_scores, num_nodes):
        device = x.device
        x_transformed = self.linear(x)

        edge_info = edges_with_attributes.to(device)
        src_nodes = edge_info[:, 0].long()
        dst_nodes = edge_info[:, 1].long()

        coefficients = edge_importance_scores

        degrees = torch.zeros(num_nodes, dtype=x.dtype, device=device)
        degrees.index_add_(0, dst_nodes, coefficients)
        degrees = degrees + 1e-12
        deg_inv_sqrt = degrees.pow(-0.5)

        norm_src = deg_inv_sqrt[src_nodes]
        norm_dst = deg_inv_sqrt[dst_nodes]
        norm_coefficients = norm_src * coefficients * norm_dst

        messages = x_transformed.index_select(0, src_nodes)
        normalized_messages = messages * norm_coefficients.unsqueeze(1)
        aggregated_messages = torch.zeros_like(x_transformed)
        aggregated_messages.scatter_add_(0, dst_nodes.unsqueeze(1).expand(-1, x_transformed.size(1)),
                                         normalized_messages)

        return aggregated_messages





class CurvatureWeightedGCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, edge_rnn, dropout=0.5):
        super(CurvatureWeightedGCN, self).__init__()
        self.edge_rnn = edge_rnn
        self.conv1 = CurvatureWeightedMessagePassing(in_channels, hidden_channels)
        self.conv2 = CurvatureWeightedMessagePassing(hidden_channels, out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edges_with_attributes, edge_kw_seq, num_nodes):
        edge_importance_scores = self.edge_rnn(edge_kw_seq)

        x = self.dropout(x)
        x = self.conv1(x, edges_with_attributes, edge_importance_scores, num_nodes)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edges_with_attributes, edge_importance_scores, num_nodes)

        return F.log_softmax(x, dim=1)




def load_data(path):
    data = torch.load(path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
    edge_index = data["edge_index"]
    values = data["entropies"]
    weights = data["weights"]
    return edge_index, values, weights



dataset = Planetoid(root=r'D:\data', name='Cora', transform=NormalizeFeatures())
#dataset = Planetoid(root=r'D:\data', name='Citeseer', transform=NormalizeFeatures())
#dataset = Planetoid(root=r'D:\data', name='Pubmed', transform=NormalizeFeatures())
#dataset = Coauthor(root=r'D:\data', name='CS')
#dataset = Amazon(root=r'D:\data', name='Photo')
#dataset = WebKB(root=r'D:\data', name='Cornell')
#dataset = WebKB(root=r'D:\data', name='texas')
#dataset = WebKB(root=r'D:\data', name='Wisconsin')
#dataset = WikipediaNetwork(root=r'D:\data', name='Chameleon', transform=NormalizeFeatures())
#dataset = Actor(root=r'D:\data')
data = dataset[0]
num_nodes = data.num_nodes


train_ratio = 0.2
val_ratio = 0.1
test_ratio = 0.7
num_train = int(train_ratio * num_nodes)
num_val = int(val_ratio * num_nodes)
num_test = int(test_ratio * num_nodes)
perm = torch.randperm(num_nodes)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[perm[:num_train]] = True
val_mask = torch.zeros(num_nodes, dtype=torch.bool)
val_mask[perm[num_train:num_train + num_val]] = True
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask[perm[num_train + num_val:num_train + num_val + num_test]] = True
data.train_mask = train_mask
data.val_mask = val_mask
data.test_mask = test_mask

print(f"Dataset: {dataset}")
print(f"Number of classes: {dataset.num_classes}")
print(f"Number of node features: {dataset.num_node_features}")
print(f"Graph: {data}")


pt_file_path= r"dlecora_entropy_flow.pt"
edge_index_from_file, entropies, weights = load_data(pt_file_path)

num_time_steps, num_edges_file = entropies.shape
edge_kw_seq = torch.stack([entropies.T, weights.T], dim=-1)

print(f"Edge index from file shape: {edge_index_from_file.shape}")
print(f"Entropies shape: {entropies.shape}")
print(f"Weights shape: {weights.shape}")
print(f"Edge sequence shape (E, T, 2): {edge_kw_seq.shape}")

entropies_1d = entropies[-1, :].flatten()
weights_1d = weights[-1, :].flatten()

num_edges_from_file = edge_index_from_file.size(1)
if num_edges_from_file != entropies.size(1) or num_edges_from_file != weights.size(1):
    raise ValueError(
        f"Edge number mismatch: {num_edges_from_file} vs "
        f"{entropies.size(1)} / {weights.size(1)}"
    )

num_nodes = data.x.size(0)


src_to_dst_index = edge_index_from_file
dst_to_src_index = edge_index_from_file[[1, 0]]
expanded_edge_index = torch.cat([src_to_dst_index, dst_to_src_index], dim=1)
expanded_entropies = torch.cat([entropies_1d, entropies_1d], dim=0)
expanded_weights = torch.cat([weights_1d, weights_1d], dim=0)


expanded_edge_kw_seq = torch.cat([edge_kw_seq, edge_kw_seq], dim=0)  # [2E, T, 2]


self_loop_index = torch.arange(
    num_nodes,
    dtype=torch.long,
    device=expanded_edge_index.device
).unsqueeze(0).repeat(2, 1)

self_loop_entropies = torch.zeros(num_nodes,
    dtype=expanded_entropies.dtype,
    device=expanded_entropies.device
)
self_loop_weights = torch.ones(
    num_nodes,
    dtype=expanded_weights.dtype,
    device=expanded_weights.device
)

self_loop_kw_seq = torch.zeros(
    (num_nodes, num_time_steps, 2),
    dtype=expanded_edge_kw_seq.dtype,
    device=expanded_edge_kw_seq.device
)
self_loop_kw_seq[:, :, 1] = 1.0


combined_edge_index = torch.cat([expanded_edge_index, self_loop_index], dim=1)
combined_entropies = torch.cat([expanded_entropies, self_loop_entropies], dim=0)
combined_weights = torch.cat([expanded_weights, self_loop_weights], dim=0)
combined_edge_kw_seq = torch.cat([expanded_edge_kw_seq, self_loop_kw_seq], dim=0)


edges_with_attributes = torch.stack(
    [
        combined_edge_index[0],
        combined_edge_index[1],
        combined_entropies,
        combined_weights
    ],
    dim=1
)




device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_epoch(model, data, edges_with_attributes, edge_kw_seq, optimizer, criterion, num_nodes):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, edges_with_attributes, edge_kw_seq, num_nodes)
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()

def evaluate(model, data, mask, edges_with_attributes, edge_kw_seq, num_nodes):
    model.eval()
    with torch.no_grad():
        out = model(data.x, edges_with_attributes, edge_kw_seq, num_nodes)
        pred = out.argmax(dim=1)
        correct = (pred[mask] == data.y[mask]).sum().item()
        acc = correct / mask.sum().item()
    return acc





def train_model_fixed_edges(num_nodes, data, edges_with_attributes, edge_kw_seq,
                            lr, weight_decay, dropout, hidden_dim,
                            max_epochs=2000, patience=200, return_val=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    edge_rnn = EdgeRNN(input_dim=2, hidden_dim=hidden_dim, output_dim=1)
    model = CurvatureWeightedGCN(
        in_channels=data.num_node_features,
        hidden_channels=hidden_dim,
        out_channels=len(data.y.unique()),
        edge_rnn=edge_rnn,
        dropout=dropout
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        train_epoch(model, data, edges_with_attributes, edge_kw_seq, optimizer, criterion, num_nodes)
        val_acc = evaluate(model, data, data.val_mask, edges_with_attributes, edge_kw_seq, num_nodes)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break


    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    else:
        print("Warning: No improvement during training, using final model.")

    if return_val:
        return best_val_acc
    else:
        test_acc = evaluate(model, data, data.test_mask, edges_with_attributes, edge_kw_seq, num_nodes)
        return test_acc


def objective(trial):

    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    dropout = trial.suggest_categorical("dropout", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])


    val_acc = train_model_fixed_edges(
        num_nodes, data, edges_with_attributes, combined_edge_kw_seq,
        lr=lr, weight_decay=weight_decay, dropout=dropout, hidden_dim=hidden_dim,
        return_val=True
    )
    return val_acc


study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100)

print("Best hyperparameters:", study.best_trial.params)
print(f"Best validation accuracy: {study.best_value:.4f}")


best_params = study.best_trial.params
num_experiments = 10
test_accuracies = []

for i in range(num_experiments):
    acc = train_model_fixed_edges(
        num_nodes, data, edges_with_attributes, combined_edge_kw_seq,
        lr=best_params["lr"],
        weight_decay=best_params["weight_decay"],
        dropout=best_params["dropout"],
        hidden_dim=best_params["hidden_dim"],
        return_val=False
    )
    test_accuracies.append(acc)
    print(f"Run {i + 1}: Test Accuracy = {acc:.4f}")

acc_tensor = torch.tensor(test_accuracies)
print(f"\nMean Test Accuracy: {acc_tensor.mean():.4f}")
print(f"Variance of Test Accuracy: {acc_tensor.var():.6f}")