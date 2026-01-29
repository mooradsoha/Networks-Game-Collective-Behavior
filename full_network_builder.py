import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from tqdm import tqdm
import gc

# === FILE PATHS ===
belief_file = "rci.csv"
meta_file = "dsp_soha_data.csv"
correction_file = "respondant, conc, correction.csv"
accept_file = "respondants, conc, accept.csv"
friendship_file = "respondant, conc, frinedship.csv"

# === BELIEF SCORING SYSTEM ===
belief_score_map = {
    "BD": 1, "GE": 1, "NC": 1, "INF": 1,
    "ST": 0, "SD": 0, "UN": 0,
    "SF": -1
}

role_shapes = {"A": "o", "B": "s", "C": "^"}
role_labels = {
    "A": "People with Epilepsy (PwE)",
    "B": "Family & Friends",
    "C": "Others"
}

# === STEP 1: Load Belief Data ===
belief_df = pd.read_csv(belief_file)
data_long = pd.melt(
    belief_df,
    id_vars=["R_CODE"],
    value_vars=["CONC", "INFEC"],
    var_name="question",
    value_name="belief"
)
data_long.dropna(subset=["R_CODE", "belief"], inplace=True)
data_long["belief"] = data_long["belief"].astype(str).str.strip()
data_long = data_long[data_long["belief"].str.lower().isin(["", "na", "nan"]) == False]

# === STEP 1.5: Create Bipartite Graph ===
from networkx.algorithms import bipartite

B = nx.Graph()
respondents_set = set(data_long["R_CODE"].astype(str))
beliefs_set = set(data_long["belief"])

B.add_nodes_from(respondents_set, bipartite="respondent")
B.add_nodes_from(beliefs_set, bipartite="belief")

for _, row in data_long.iterrows():
    B.add_edge(str(row["R_CODE"]), row["belief"])

print(f" Bipartite Graph Created: {B.number_of_nodes()} nodes, {B.number_of_edges()} edges")

# === STEP 2: Project Bipartite to Unipartite Graph (Respondent-Only View) ===
G = bipartite.weighted_projected_graph(B, respondents_set)

# === STEP 2: Build Graph ===
pair_counter = Counter()
for belief, group in data_long.groupby("belief"):
    respondents = group["R_CODE"].astype(str).tolist()
    for i in range(len(respondents)):
        for j in range(i + 1, len(respondents)):
            pair = tuple(sorted((respondents[i], respondents[j])))
            pair_counter[pair] += 1

G = nx.Graph()
respondents = data_long["R_CODE"].astype(str).unique()
G.add_nodes_from(respondents)
for (u, v), w in pair_counter.items():
    G.add_edge(u, v, weight=w)

print(f" Graph Created: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# === STEP 3: Build Node DataFrame ===
meta = pd.read_csv(meta_file)
meta_roles = meta[["R_CODE", "RELATION"]].rename(columns={"RELATION": "role"})

main_belief = data_long.drop_duplicates("R_CODE")[["R_CODE", "belief"]].copy()
main_belief["belief_score"] = main_belief["belief"].map(belief_score_map)

node_df = pd.DataFrame({"R_CODE": list(G.nodes)})
node_df = node_df.merge(main_belief[["R_CODE", "belief_score"]], on="R_CODE", how="left")
node_df = node_df.merge(meta_roles, on="R_CODE", how="left")

# === STEP 4: Add Correct/Accept/Friend Columns ===
def map_belief_score(val):
    return belief_score_map.get(str(val).strip(), None)

for fname, label in zip(
    [correction_file, accept_file, friendship_file],
    ["correct_others", "acceptance_view", "friendship_view"]
):
    df = pd.read_csv(fname)[["R_CODE", "CONC"]].rename(columns={"CONC": label})
    df[label + "_code"] = df[label].map(map_belief_score)
    node_df = node_df.merge(df[["R_CODE", label + "_code"]], on="R_CODE", how="left")

# === STEP 5: Apply Attributes to Graph ===
nx.set_node_attributes(G, node_df.set_index("R_CODE").to_dict("index"))

# === STEP 6: Calculate Centralities ===
deg_cent = nx.degree_centrality(G)
bet_cent = nx.betweenness_centrality(G)
clo_cent = nx.closeness_centrality(G)
eig_cent = nx.eigenvector_centrality(G, max_iter=1000)

node_df["degree_centrality"] = node_df["R_CODE"].map(deg_cent)
node_df["betweenness_centrality"] = node_df["R_CODE"].map(bet_cent)
node_df["closeness_centrality"] = node_df["R_CODE"].map(clo_cent)
node_df["eigenvector_centrality"] = node_df["R_CODE"].map(eig_cent)

nx.set_node_attributes(G, node_df.set_index("R_CODE").to_dict("index"))

# === STEP 6.5: Triadic Closure & Structural Balance Analysis (Robust) ===

# (You can keep or comment out this section if memory is an issue)
triangles_dict = nx.triangles(G)
node_df["triangle_count"] = node_df["R_CODE"].map(triangles_dict)

# === STEP 7: Graph-Level Metrics ===
apl = nx.average_shortest_path_length(G) if nx.is_connected(G) else "Graph not connected"
diameter = nx.diameter(G) if nx.is_connected(G) else "Graph not connected"
density = nx.density(G)

print(f"\n Graph Metrics:")
print(f"➤ Average Path Length: {apl}")
print(f"➤ Diameter: {diameter}")
print(f"➤ Density: {density:.4f}")

# === STEP 8: Plotting (Original Network) ===
def plot_graph(G, title="Belief Network with Roles & Centralities"):
    fig, ax = plt.subplots(figsize=(13, 10))
    pos = nx.spring_layout(G, seed=42)

    roles = nx.get_node_attributes(G, "role")
    scores = nx.get_node_attributes(G, "belief_score")

    for role_code, shape in role_shapes.items():
        group_nodes = [n for n in G.nodes if roles.get(n) == role_code]
        colors = [scores.get(n, 0) for n in group_nodes]
        nx.draw_networkx_nodes(
            G, pos, nodelist=group_nodes, node_color=colors,
            node_shape=shape, cmap=plt.cm.RdYlGn,
            vmin=-1, vmax=1, node_size=60,
            alpha=0.85, label=role_labels.get(role_code, role_code)
        )

    weights = [G[u][v]["weight"] for u, v in G.edges()]
    nx.draw_networkx_edges(G, pos, alpha=0.2, width=[w * 0.3 for w in weights])

    ax.set_title(title)
    ax.axis("off")
    text = (
        f"Nodes: {G.number_of_nodes()} | Edges: {G.number_of_edges()}\n"
        f"APL: {apl if isinstance(apl, str) else round(apl, 3)} | "
        f"Diameter: {diameter} | Density: {round(density, 4)}"
    )
    plt.text(0.01, 0.01, text, transform=ax.transAxes, fontsize=10,
             bbox=dict(facecolor='white', alpha=0.6, edgecolor='gray'))

    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlGn, norm=plt.Normalize(vmin=-1, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Belief Score (-1 = Stigmatizing, +1 = Accurate)")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig("belief_network_with_metrics.png", dpi=300)
    plt.show()

plot_graph(G)

# === STEP 9: EXPORT ===
nx.write_graphml(G, "full_belief_network.graphml")
node_df.to_csv("belief_node_attributes.csv", index=False)
print(" Exported: full_belief_network.graphml, belief_node_attributes.csv, belief_network_with_metrics.png")

# === STEP 10: BELIEF PROPAGATION (SIR-LIKE MESSAGE PASSING) ===

def belief_propagation_sir(G, initial_nodes, max_iter=10, beta=0.3, gamma=0.1):
    """
    Simulate belief propagation using an SIR-like model.
    Args:
        G: NetworkX graph (with 'belief_score' attributes).
        initial_nodes: List of nodes to seed the belief.
        beta: Transmission rate (scaled by edge weights).
        gamma: Recovery rate (resistance to belief change).
        max_iter: Maximum iterations.
    """
    # Initialize states
    for n in G.nodes:
        G.nodes[n]['state'] = 'S'  # Susceptible
        G.nodes[n]['new_belief'] = G.nodes[n]['belief_score']

    # Seed initial believers
    for n in initial_nodes:
        G.nodes[n]['state'] = 'I'
        G.nodes[n]['new_belief'] = 1.0  # Max belief

    # Iterate
    for _ in tqdm(range(max_iter), desc="Belief Propagation"):
        for n in G.nodes:
            if G.nodes[n]['state'] == 'I':
                # Spread belief to neighbors
                for neighbor in G.neighbors(n):
                    if G.nodes[neighbor]['state'] == 'S':
                        edge_weight = G[n][neighbor]['weight']
                        prob = beta * edge_weight * (1 - abs(G.nodes[neighbor]['belief_score']))
                        if np.random.random() < prob:
                            G.nodes[neighbor]['new_belief'] = min(
                                1.0,
                                G.nodes[neighbor]['belief_score'] + (1 - G.nodes[neighbor]['belief_score']) * 0.5
                            )

                # Recover/resist
                if np.random.random() < gamma:
                    G.nodes[n]['state'] = 'R'
                    G.nodes[n]['new_belief'] = -1.0

        # Update beliefs and states
        for n in G.nodes:
            if 'new_belief' in G.nodes[n]:
                G.nodes[n]['belief_score'] = G.nodes[n]['new_belief']
                if G.nodes[n]['new_belief'] >= 0.8:
                    G.nodes[n]['state'] = 'I'
                elif G.nodes[n]['new_belief'] <= -0.8:
                    G.nodes[n]['state'] = 'R'
                else:
                    G.nodes[n]['state'] = 'S'

    return G

def plot_propagation(G, title="Belief Propagation"):
    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(12, 8))

    # Color by state
    state_colors = {'S': 'gray', 'I': 'green', 'R': 'red'}
    colors = [state_colors[G.nodes[n]['state']] for n in G.nodes]

    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=50)
    nx.draw_networkx_edges(G, pos, alpha=0.1)

    plt.title(title)
    plt.axis('off')
    plt.show()

# === Select seed nodes (top 5% by degree centrality) ===
num_seeds = max(1, int(0.05 * len(G)))
seeds = sorted(G.nodes, key=lambda x: G.nodes[x]['degree_centrality'], reverse=True)[:num_seeds]
print(f"Seed nodes for propagation: {seeds}")

# === Run propagation ===
G_prop = belief_propagation_sir(G, seeds, beta=0.2, gamma=0.05, max_iter=10)

# === Visualize propagation result ===
plot_propagation(G_prop, title="Belief Propagation (Final State)")

# === Optionally, export final states ===
final_states = pd.DataFrame({
    "R_CODE": list(G_prop.nodes),
    "final_belief_score": [G_prop.nodes[n]['belief_score'] for n in G_prop.nodes],
    "final_state": [G_prop.nodes[n]['state'] for n in G_prop.nodes]
})
final_states.to_csv("belief_propagation_final_states.csv", index=False)
print(" Exported: belief_propagation_final_states.csv")
