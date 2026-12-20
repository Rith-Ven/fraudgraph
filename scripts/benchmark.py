import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fastapi.testclient import TestClient

from app.data.generator import generate_transactions
from app.graph.builder import build_transaction_graph
from app.services.inference import FraudInferenceService
from app.main import create_app


def benchmark_graphs(service):

    results = []

    for size in [1000, 6000, 10000]:

        df = generate_transactions(
            n_transactions=size,
            n_accounts=max(60, size // 25),
            seed=50,
            split="benchmark",
        )

        # Warm up graph construction and inference.
        graph = build_transaction_graph(df)
        service.score_graph(graph)

        build_times = []
        inference_times = []

        for _ in range(5):

            start = time.perf_counter()

            graph = build_transaction_graph(df)

            build_times.append(
                (time.perf_counter() - start) * 1000
            )

            start = time.perf_counter()

            scores = service.score_graph(graph)

            inference_times.append(
                (time.perf_counter() - start) * 1000
            )

            assert len(scores) == size

        result = {
            "nodes": size,
            "edges": graph.number_of_edges(),
            "graph_build_ms": float(
                np.mean(build_times)
            ),
            "inference_ms": float(
                np.mean(inference_times)
            ),
            "inference_transactions_per_second": float(
                size / (np.mean(inference_times) / 1000)
            ),
        }

        results.append(result)

    return results


def benchmark_api(service, size=500):

    df = generate_transactions(
        n_transactions=size,
        n_accounts=60,
        seed=51,
        split="benchmark_api",
    )

    df = df.sort_values(
        ["timestamp", "transaction_id"]
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
    ).map(lambda timestamp: timestamp.isoformat())

    fields = [
        "transaction_id",
        "account_id",
        "merchant_id",
        "device_id",
        "amount",
        "timestamp",
    ]

    records = df[fields].to_dict(
        orient="records"
    )

    results = []

    for batch_size in [1, 100, 500]:

        print(
            f"\nBenchmarking API "
            f"with batch size {batch_size}..."
        )

        # Use an independent database for a fair comparison.
        with tempfile.TemporaryDirectory() as directory:

            app = create_app(
                db_path=str(
                    Path(directory) / "benchmark.db"
                ),
                inference_service=service,
            )

            latencies = []
            completed = 0

            with TestClient(app) as client:

                client.get("/health").raise_for_status()

                start = time.perf_counter()

                for i in range(
                    0,
                    len(records),
                    batch_size,
                ):

                    batch = records[
                        i:i + batch_size
                    ]

                    request_start = time.perf_counter()

                    if batch_size == 1:

                        response = client.post(
                            "/transactions",
                            json=batch[0],
                        )

                    else:

                        response = client.post(
                            "/transactions/batch",
                            json={"transactions": batch},
                        )

                    response.raise_for_status()

                    payload = response.json()

                    if batch_size == 1:

                        completed += 1

                    else:

                        completed += payload["processed"]

                    latencies.append(
                        (
                            time.perf_counter()
                            - request_start
                        ) * 1000
                    )

                elapsed = time.perf_counter() - start

                summary = client.get("/summary").json()

                assert summary["total_transactions"] == size
                assert completed == size

            results.append({
                "batch_size": batch_size,
                "completed": completed,
                "requests": len(latencies),
                "elapsed_seconds": elapsed,
                "transactions_per_second": (
                    completed / elapsed
                ),
                "average_request_latency_ms": float(
                    np.mean(latencies)
                ),
            })

    return results


def main():

    torch.set_num_threads(2)

    service = FraudInferenceService()

    print("\nFraudGraph Performance Benchmark")
    print("-" * 60)

    graph_results = benchmark_graphs(service)

    print("\nGraph Construction and GNN Inference")
    print("-" * 60)

    print(
        pd.DataFrame(graph_results)
        .round(2)
        .to_string(index=False)
    )

    api_results = benchmark_api(service)

    print("\nAPI Processing Benchmark")
    print("-" * 60)

    print(
        pd.DataFrame(api_results)
        .round(2)
        .to_string(index=False)
    )

    single = api_results[0][
        "transactions_per_second"
    ]

    best_batch = max(
        api_results,
        key=lambda r: r["transactions_per_second"],
    )

    speedup = (
        best_batch["transactions_per_second"] / single
    )

    print(
        f"\nBest batch size: "
        f"{best_batch['batch_size']}"
    )

    print(f"Batch processing speedup: {speedup:.2f}x")

    results = {
        "graph_benchmarks": graph_results,
        "api_benchmarks": api_results,
        "batch_speedup": speedup,
    }

    output_path = Path(
        "artifacts/benchmark_results.json"
    )

    with open(output_path, "w") as file:

        json.dump(results, file, indent=4)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()