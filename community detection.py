import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from sklearn import preprocessing, metrics



class CohesionFlow:
    def __init__(self, G, weight="weight"):
        self.G = G.copy()
        self.weight = weight
        for u, v in self.G.edges():
            if self.weight not in self.G[u][v]:
                self.G[u][v][self.weight] = 1.0


    def _local_structure(self, x, y):
        Nx = set(self.G.neighbors(x)) | {x}
        Ny = set(self.G.neighbors(y)) | {y}
        Nxy = set(self.G.neighbors(x)) & set(self.G.neighbors(y))
        A = (sum(1 / self.G[x][u][self.weight] for u in Nx - Ny)+ sum(1 / self.G[y][u][self.weight] for u in Ny - Nx))
        B = (sum(1 / self.G[x][z][self.weight] + 1 / self.G[y][z][self.weight] for z in Nxy))
        if A+B == 0:
            return 0.0
        return (A-B) / (A+B)

    def compute_cohesion(self):
        for u, v in self.G.edges():
            C_tilde = self._local_structure(u, v)
            self.G[u][v]["cohesion"] = np.exp(C_tilde)



    def compute_cohesion_flow(self, iterations=10, step=0.1):
        self.compute_cohesion()
        for it in range(iterations):
            for u, v in self.G.edges():
                self.G[u][v][self.weight] = self.G[u][v][self.weight] + step * self.G[u][v]["cohesion"]
            self.compute_cohesion()
        return self.G



class LocalEntropyflow:
    def __init__(self, G, alpha, weight='weight'):
        self.G = G.copy()
        self.alpha = alpha
        self.weight = weight

    def _local_distribution(self, x, y):
        mu = {}
        mu[x] = self.alpha
        neighbors_x = set(self.G.neighbors(x)) | {x}
        neighbors_y = set(self.G.neighbors(y)) | {y}
        exclusive_y = neighbors_y - neighbors_x
        neighbors_x_only = neighbors_x - {x}
        if neighbors_x_only:
            total_wx = sum(self.G[x][nbr].get(self.weight, 1.0) for nbr in neighbors_x_only)
            coef = self.alpha * (1 - self.alpha) if exclusive_y else (1 - self.alpha)
            for nbr in neighbors_x_only:
                w = self.G[x][nbr].get(self.weight, 1.0)
                mu[nbr] = coef * w / total_wx
        if exclusive_y:
            total_wy = sum(self.G[y][nbr].get(self.weight, 1.0) for nbr in exclusive_y)
            for nbr in exclusive_y:
                w = self.G[y][nbr].get(self.weight, 1.0)
                mu[nbr] = (1 - self.alpha) ** 2 * w / total_wy
        return mu

    def _symmetric_kl(self, x, y):
        mu_x = self._local_distribution(x, y)
        mu_y = self._local_distribution(y, x)
        all_nodes = set(mu_x) | set(mu_y)
        kl = sum(mu_x[n] * np.log(mu_x[n] / mu_y[n]) +
                 mu_y[n] * np.log(mu_y[n] / mu_x[n])
                 for n in all_nodes)
        return kl

    def compute_entropy(self):
        for u, v in self.G.edges():
            self.G[u][v]["entropy"] = float(self._symmetric_kl(u, v))

    def compute_entropy_flow(self, iterations=5, step=0.01):
        self.compute_entropy()
        for i in range(iterations):
            for u, v in self.G.edges():
                self.G[u][v][self.weight] = self.G[u][v].get(self.weight, 1.0) + step * self.G[u][v]["entropy"]
            self.compute_entropy()
        return self.G




class GlobalEntropyflow:
    def __init__(self, G, alpha, weight='weight'):
        self.G = G.copy()
        self.alpha = alpha
        self.weight = weight
        self._cache = {}

    def get_neighbors_distribution(self, start_node):
        if start_node in self._cache:
            return self._cache[start_node].copy()
        node_distributions = {}
        current_layer = {start_node: 1}
        visited_nodes = set([start_node])

        while current_layer:
            next_layer = {}
            for node, probability in current_layer.items():
                stay = self.alpha * probability
                move = (1 - self.alpha) * probability
                node_distributions[node] = node_distributions.get(node, 0) + stay
                nbrs = [nbr for nbr in self.G.neighbors(node) if nbr not in visited_nodes]
                if nbrs:
                    total_weights = sum(self.G[node][nbr].get(self.weight, 1.0) for nbr in nbrs)
                    for nbr in nbrs:
                        edge_weight = self.G[node][nbr].get(self.weight, 1.0)
                        next_prob = move * edge_weight / total_weights
                        next_layer[nbr] = next_layer.get(nbr, 0) + next_prob
                else:
                    node_distributions[node] = node_distributions.get(node, 0) + move

            if not next_layer:
                break
            visited_nodes.update(next_layer.keys())
            current_layer = next_layer
        self._cache[start_node] = node_distributions.copy()
        return node_distributions.copy()

    def _kl_divergence(self, source, target):
        dist_x = self.get_neighbors_distribution(source)
        dist_y = self.get_neighbors_distribution(target)
        all_nodes = set(dist_x.keys()) | set(dist_y.keys())
        px = np.array([dist_x[node] for node in all_nodes])
        py = np.array([dist_y[node] for node in all_nodes])
        kl = np.sum(px * np.log(px / py))
        return float(kl)

    def _compute_entropy_single_edge(self, u, v):
        kl_uv = self._kl_divergence(u, v)
        kl_vu = self._kl_divergence(v, u)
        entropy = kl_uv + kl_vu
        return {(u, v): float(entropy)}

    def compute_entropy(self):
        self._cache.clear()
        for u, v in self.G.edges():
            entropy_dict = self._compute_entropy_single_edge(u, v)
            self.G[u][v]["entropy"] = list(entropy_dict.values())[0]

    def compute_entropy_flow(self, iterations=5, step=0.01):
        self.compute_entropy()
        for i in range(iterations):
            for u, v in self.G.edges():
                self.G[u][v][self.weight] = self.G[u][v].get(self.weight, 1.0) + step * self.G[u][v]["entropy"]
            self._cache.clear()
            self.compute_entropy()
        return self.G




def ARI(G, clustering, clustering_label="group"):
    complex_list = nx.get_node_attributes(G, clustering_label)
    le = preprocessing.LabelEncoder()
    y_true = le.fit_transform(list(complex_list.values()))
    if isinstance(clustering, dict):
        y_pred = np.array([clustering[v] for v in complex_list.keys()])
    elif isinstance(clustering[0], set):
        predict_dict = {c: idx for idx, comp in enumerate(clustering) for c in comp}
        y_pred = np.array([predict_dict[v] for v in complex_list.keys()])
    elif isinstance(clustering, list):
        y_pred = clustering
    else:
        return -1
    return metrics.adjusted_rand_score(y_true, y_pred)


def NMI(G, clustering, clustering_label="group"):
    complex_list = nx.get_node_attributes(G, clustering_label)
    le = preprocessing.LabelEncoder()
    y_true = le.fit_transform(list(complex_list.values()))
    if isinstance(clustering, dict):
        y_pred = np.array([clustering[v] for v in complex_list.keys()])
    elif isinstance(clustering[0], set):
        predict_dict = {c: idx for idx, comp in enumerate(clustering) for c in comp}
        y_pred = np.array([predict_dict[v] for v in complex_list.keys()])
    elif isinstance(clustering, list):
        y_pred = clustering
    else:
        return -1
    return metrics.normalized_mutual_info_score(y_true, y_pred)


def check_accuracy(G_origin, weight="weight", clustering_label="group"):
    G = G_origin.copy()
    modularity, ari, nmi = [], [], []

    weights = list(nx.get_edge_attributes(G, weight).values())
    maxw = max(weights)
    minw = min(weights)
    cutoff_range = np.arange(maxw, minw, -0.01)

    for cutoff in cutoff_range:
        G_cut = G.copy()
        edge_trim_list = [(n1, n2) for n1, n2 in G_cut.edges() if G_cut[n1][n2][weight] > cutoff]
        G_cut.remove_edges_from(edge_trim_list)
        if G_cut.number_of_edges() == 0:
            break
        clustering = {c: idx for idx, comp in enumerate(nx.connected_components(G_cut)) for c in comp}
        c_communities = list(nx.connected_components(G_cut))
        modularity.append(nx.community.modularity(G_cut, c_communities))
        ari.append(ARI(G_cut, clustering, clustering_label=clustering_label))
        nmi.append(NMI(G_cut, clustering, clustering_label=clustering_label))
    plt.figure(figsize=(13, 8))
    colors = ['#FF4E50', '#00C9FF', '#92D050']
    plt.plot(cutoff_range[:len(modularity)], modularity,
             label='Modularity', color=colors[0],
             linewidth=3.5, alpha=0.9, marker='',
             linestyle='-', markersize=0)
    plt.plot(cutoff_range[:len(ari)], ari,
             label='ARI', color=colors[1],
             linewidth=3.5, alpha=0.9, marker='',
             linestyle='-', markersize=0)
    plt.plot(cutoff_range[:len(nmi)], nmi,
             label='NMI', color=colors[2],
             linewidth=3.5, alpha=0.9, marker='',
             linestyle='-', markersize=0)
    plt.fill_between(cutoff_range[:len(modularity)], 0, modularity,
                     color=colors[0], alpha=0.15, label='_nolegend_')
    plt.fill_between(cutoff_range[:len(ari)], 0, ari,
                     color=colors[1], alpha=0.15, label='_nolegend_')
    plt.fill_between(cutoff_range[:len(nmi)], 0, nmi,
                     color=colors[2], alpha=0.15, label='_nolegend_')
    if modularity:
        max_mod_idx = np.argmax(modularity)
        plt.scatter(cutoff_range[max_mod_idx], modularity[max_mod_idx],
                    color=colors[0], s=120, zorder=5,
                    edgecolors='white', linewidth=2,
                    marker='o', label=f'Max Modularity: {max(modularity):.3f}')

    if ari:
        max_ari_idx = np.argmax(ari)
        plt.scatter(cutoff_range[max_ari_idx], ari[max_ari_idx],
                    color=colors[1], s=120, zorder=5,
                    edgecolors='white', linewidth=2,
                    marker='s', label=f'Max ARI: {max(ari):.3f}')

    if nmi:
        max_nmi_idx = np.argmax(nmi)
        plt.scatter(cutoff_range[max_nmi_idx], nmi[max_nmi_idx],
                    color=colors[2], s=120, zorder=5,
                    edgecolors='white', linewidth=2,
                    marker='^', label=f'Max NMI: {max(nmi):.3f}')
    plt.xlabel("Edge Weight Cutoff", fontsize=15, fontweight='bold', labelpad=12)
    plt.ylabel("Metric Value", fontsize=15, fontweight='bold', labelpad=12)
    plt.title("Community Detection Analysis: Metrics vs Edge Weight Cutoff",
              fontsize=17, fontweight='bold', pad=20,
              color='#2C3E50')
    legend = plt.legend(fontsize=12, frameon=True,
                        shadow=True, fancybox=True,
                        borderpad=1, loc='upper right',
                        facecolor='white', edgecolor='#BDC3C7')
    legend.get_frame().set_alpha(0.95)
    plt.grid(True, alpha=0.25, linestyle='-', linewidth=0.8, color='#7F8C8D')
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_color('#34495E')
    ax.spines['bottom'].set_color('#34495E')
    ax.tick_params(axis='both', which='major', labelsize=12,
                   width=1.5, length=6, color='#34495E')
    all_metrics = modularity + ari + nmi
    if all_metrics:
        y_min = min(all_metrics)
        y_max = max(all_metrics)
        plt.ylim(max(y_min - 0.08, -0.05), min(y_max + 0.08, 1.05))
    ax.set_facecolor('#F8F9FA')
    ax.set_axisbelow(True)
    plt.figtext(0.98, 0.02, 'Community Detection Analysis',
                fontsize=10, color='gray', ha='right', alpha=0.7)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.show()
    return max(ari), max(nmi), max(modularity)







def main():
    G = nx.read_gexf(r'D\karate.gexf')
    print("\n=========================")
    print("Performing Cohesion Flow...")
    print("=========================")
    cohesion_flow = CohesionFlow(G)
    G_cohesion = cohesion_flow.compute_cohesion_flow(iterations=30,step=0.1)
    print("\n=========================")
    print("Performing Entropy Flow...")
    print("=========================")
    entropy_flow = LocalEntropyflow(G_cohesion,alpha=0.5)
    G_final = entropy_flow.compute_entropy_flow(iterations=40,step=0.1)
    print("\n=========================")
    print("Evaluating Community Detection...")
    print("=========================")
    max_ari, max_nmi, max_mod = check_accuracy(
        G_final,
        weight="weight",
        clustering_label="club"
    )
    print("\nFinal Results:")
    print(f"Max ARI        : {max_ari:.4f}")
    print(f"Max NMI        : {max_nmi:.4f}")
    print(f"Max Modularity : {max_mod:.4f}")



if __name__ == "__main__":
    main()