import os

import httpx
import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.graph.builder import build_transaction_graph


API_URL = os.getenv(
    "FRAUDGRAPH_API_URL",
    "http://127.0.0.1:8000",
)


st.set_page_config(
    page_title="FraudGraph",
    page_icon="🛡️",
    layout="wide",
)


def fetch(endpoint, params=None):

    response = httpx.get(
        f"{API_URL}{endpoint}",
        params=params,
        timeout=30.0,
    )

    response.raise_for_status()

    return response.json()


def create_network_figure(graph, target, lookup):

    # Find immediate historical neighbors.
    first_hop = set(
        graph.predecessors(target)
    )

    # Find neighbors of those neighbors.
    second_hop = {
        previous
        for neighbor in first_hop
        for previous in graph.predecessors(neighbor)
    }

    selected_nodes = (
        {target} | first_hop | second_hop
    )

    subgraph = graph.subgraph(selected_nodes)

    positions = nx.spring_layout(
        subgraph,
        seed=42,
    )

    edge_x = []
    edge_y = []

    for source, destination in subgraph.edges():

        x0, y0 = positions[source]
        x1, y1 = positions[destination]

        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(
            width=1,
            color="#64748b",
        ),
        hoverinfo="none",
        showlegend=False,
    )

    node_x = []
    node_y = []
    node_colors = []
    node_sizes = []
    hover_text = []

    for node in subgraph.nodes():

        x, y = positions[node]

        transaction_id = graph.nodes[node][
            "transaction_id"
        ]

        record = lookup[transaction_id]

        risk = record["risk_score"]

        node_x.append(x)
        node_y.append(y)

        node_colors.append(
            "#ef4444"
            if record["flagged"]
            else "#14b8a6"
        )

        node_sizes.append(
            30 if node == target else 13
        )

        hover_text.append(
            f"Transaction: {transaction_id}<br>"
            f"Amount: ${record['amount']:.2f}<br>"
            f"Risk score: {risk:.2%}<br>"
            f"Account: {record['account_id']}<br>"
            f"Device: {record['device_id']}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hovertext=hover_text,
        hoverinfo="text",
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line=dict(
                width=1,
                color="#94a3b8",
            ),
        ),
        showlegend=False,
    )

    fig = go.Figure(
        data=[edge_trace, node_trace]
    )

    fig.update_layout(
        height=500,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        dragmode="pan",
    )

    return fig, first_hop, second_hop


st.title("FraudGraph")

st.caption(
    "Graph neural network-based financial "
    "transaction risk monitoring"
)


with st.sidebar:

    st.header("Monitoring controls")

    st.button("Refresh dashboard")

    transaction_limit = st.slider(
        "Recent transactions",
        min_value=100,
        max_value=1000,
        value=500,
        step=100,
    )

    flagged_only = st.checkbox(
        "Show only flagged transactions"
    )

    search = st.text_input(
        "Search transaction or account ID"
    )


try:

    summary = fetch("/summary")

    records = fetch(
        "/transactions",
        params={"limit": transaction_limit},
    )

except httpx.HTTPError as exc:

    st.error(f"Unable to connect to the API: {exc}")
    st.stop()


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total transactions",
    summary["total_transactions"],
)

col2.metric(
    "Flagged transactions",
    summary["flagged_transactions"],
)

col3.metric(
    "Flag rate",
    f"{summary['flag_rate']:.1%}",
)

col4.metric(
    "Average risk score",
    f"{summary['average_risk_score']:.1%}",
)


if not records:

    st.info("Submit transactions to populate the dashboard.")
    st.stop()


df = pd.DataFrame(records)

df["timestamp"] = pd.to_datetime(
    df["timestamp"]
)

df["status"] = df["flagged"].map({
    True: "Flagged",
    False: "Not flagged",
})


overview_tab, explorer_tab, network_tab = st.tabs([
    "Risk Overview",
    "Transaction Explorer",
    "Network Investigation",
])


with overview_tab:

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            df,
            x="risk_score",
            color="status",
            nbins=30,
            title="Risk Score Distribution",
            color_discrete_map={
                "Flagged": "#ef4444",
                "Not flagged": "#14b8a6",
            },
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    with right:

        fig = px.scatter(
            df,
            x="amount",
            y="risk_score",
            color="status",
            title="Transaction Amount vs. Risk",
            hover_data=[
                "transaction_id",
                "account_id",
            ],
            color_discrete_map={
                "Flagged": "#ef4444",
                "Not flagged": "#14b8a6",
            },
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    st.subheader("Risk Scores Over Time")

    fig = px.scatter(
        df.sort_values("timestamp"),
        x="timestamp",
        y="risk_score",
        color="status",
        color_discrete_map={
            "Flagged": "#ef4444",
            "Not flagged": "#14b8a6",
        },
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


with explorer_tab:

    filtered = df.copy()

    if flagged_only:

        filtered = filtered[
            filtered["flagged"]
        ]

    if search:

        mask = (
            filtered["transaction_id"].str.contains(
                search,
                case=False,
                regex=False,
            )
            |
            filtered["account_id"].str.contains(
                search,
                case=False,
                regex=False,
            )
        )

        filtered = filtered[mask]

    st.subheader("Transaction History")

    st.dataframe(
        filtered.sort_values(
            "risk_score",
            ascending=False,
        )[
            [
                "transaction_id",
                "account_id",
                "merchant_id",
                "device_id",
                "amount",
                "risk_score",
                "status",
                "timestamp",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


with network_tab:

    st.subheader("Transaction Network")

    st.caption(
        "Explore historical relationships within "
        "the selected recent transaction window."
    )

    selected_id = st.selectbox(
        "Select transaction",
        df.sort_values(
            "risk_score",
            ascending=False,
        )["transaction_id"].tolist(),
    )

    graph_df = df.copy()

    graph_df["is_fraud"] = 0
    graph_df["split"] = "live"

    graph = build_transaction_graph(
        graph_df
    )

    lookup = {
        record["transaction_id"]: record
        for record in records
    }

    target = next(
        node
        for node in graph.nodes()
        if graph.nodes[node]["transaction_id"]
        == selected_id
    )

    selected = lookup[selected_id]

    fig, first_hop, second_hop = (
        create_network_figure(
            graph,
            target,
            lookup,
        )
    )

    a, b, c = st.columns(3)

    a.metric(
        "Transaction risk score",
        f"{selected['risk_score']:.1%}",
    )

    b.metric(
        "Direct historical neighbors",
        len(first_hop),
    )

    c.metric(
        "Additional two-hop neighbors",
        len(second_hop - first_hop - {target}),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Red = flagged, teal = not flagged. "
        "The larger node is the selected transaction."
    )

    st.subheader("Direct Historical Connections")

    connections = []

    for neighbor in sorted(first_hop):

        transaction_id = graph.nodes[neighbor][
            "transaction_id"
        ]

        connections.append({
            "transaction": transaction_id,
            "relationships": ", ".join(
                graph[neighbor][target]["relations"]
            ),
            "risk_score": lookup[transaction_id][
                "risk_score"
            ],
        })

    if connections:

        st.dataframe(
            pd.DataFrame(connections),
            hide_index=True,
            use_container_width=True,
        )

    else:

        st.info(
            "No earlier connected transactions "
            "in the selected window."
        )