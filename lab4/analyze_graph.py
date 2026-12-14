import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

LABELS = {
    "V1": "V1: Студент",
    "V2": "V2: UI / Веб-приложение",
    "V3": "V3: Парсер и очистка",
    "V4": "V4: LLM-генератор",
    "V5": "V5: Проверка ответов",
    "V6": "V6: SRS-планировщик",
    "V7": "V7: База данных",
    "V8": "V8: Аналитика качества",
    "V9": "V9: Уведомления",
    "V10": "V10: Команда / Куратор",
}


def load_graph(csv_path: str) -> nx.DiGraph:
    df = pd.read_csv(csv_path, index_col=0)
    G = nx.DiGraph()
    for node in df.index:
        G.add_node(node, label=LABELS.get(node, node))
    for src in df.index:
        for dst in df.columns:
            if int(df.loc[src, dst]) == 1:
                G.add_edge(src, dst)
    return G


def print_metrics(G: nx.DiGraph) -> None:
    print("=== 1. СТЕПЕНИ ВЕРШИН И ЦЕНТРАЛЬНОСТЬ ===")
    betweenness = nx.betweenness_centrality(G)
    rows = []
    for n in G.nodes():
        rows.append({
            "Вершина": LABELS[n],
            "Входящие (in)": G.in_degree(n),
            "Исходящие (out)": G.out_degree(n),
            "Сумма степеней": G.degree(n),
            "Посредничество": round(betweenness[n], 3),
        })
    metrics_df = pd.DataFrame(rows).sort_values(by="Сумма степеней", ascending=False)
    print(metrics_df.to_string(index=False))

    print("\n=== 2. СВЯЗНОСТЬ И ПУТИ ИСХОДНОГО ГРАФА ===")
    print(f"Вершин: {G.number_of_nodes()}, Рёбер: {G.number_of_edges()}")
    print(f"Сильно связных компонент (SCC): {nx.number_strongly_connected_components(G)}")
    print(f"Слабо связных компонент (WCC): {nx.number_weakly_connected_components(G)}")
    if nx.is_strongly_connected(G):
        print(f"Средняя длина кратчайшего пути: {nx.average_shortest_path_length(G):.2f}")
        print(f"Диаметр графа: {nx.diameter(G)}")


def simulate_failures(G: nx.DiGraph) -> None:
    print("\n=== 3. МОДЕЛИРОВАНИЕ ОТКАЗА (УДАЛЕНИЕ ПО ОДНОЙ ВЕРШИНЕ) ===")
    results = []
    for node in G.nodes():
        G_copy = G.copy()
        G_copy.remove_node(node)
        scc_count = nx.number_strongly_connected_components(G_copy)
        dead_ends = [n for n in G_copy.nodes() if G_copy.out_degree(n) == 0]
        orphans = [n for n in G_copy.nodes() if G_copy.in_degree(n) == 0]
        results.append({
            "Удалена": node,
            "SCC после удаления": scc_count,
            "Тупики (out=0)": ", ".join(dead_ends) if dead_ends else "-",
            "Без входа (in=0)": ", ".join(orphans) if orphans else "-",
        })
    res_df = pd.DataFrame(results).sort_values(by="SCC после удаления", ascending=False)
    print(res_df.to_string(index=False))


def draw_graph(G: nx.DiGraph, out_path: str = "graph.png") -> None:
    plt.figure(figsize=(13, 8))
    pos = nx.spring_layout(G, seed=42, k=1.4)
    node_colors = ["#ff6b6b" if n == "V7" else "#74c0fc" for n in G.nodes()]
    node_sizes = [1800 + G.degree(n) * 250 for n in G.nodes()]

    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="#1c1c1c",
        linewidths=1.4,
    )
    nx.draw_networkx_edges(
        G, pos,
        node_size=node_sizes,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=22,
        width=1.5,
        edge_color="#495057",
        connectionstyle="arc3,rad=0.14",
        min_source_margin=6,
        min_target_margin=6,
    )
    nx.draw_networkx_labels(
        G, pos,
        labels={n: n for n in G.nodes()},
        font_size=11,
        font_weight="bold",
    )

    legend_text = "\n".join(LABELS.values())
    plt.gcf().text(0.02, 0.02, legend_text, fontsize=9, bbox=dict(facecolor="white", alpha=0.85))
    plt.title(
        "Граф связей системы «Карточки для повторения из конспекта» (ОБ01)\n"
        "Красным выделена точка отказа (V7)",
        fontsize=12,
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"\nГраф сохранён в {out_path}")


if __name__ == "__main__":
    graph = load_graph("matrix.csv")
    print_metrics(graph)
    simulate_failures(graph)
    draw_graph(graph)
