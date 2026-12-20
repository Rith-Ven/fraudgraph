import argparse
import time
import uuid

import httpx
import pandas as pd

from app.data.generator import generate_transactions


# Simulates batches of incoming financial transactions 
# by sending HTTP requests to our FastAPI backend.
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--transactions",
        type = int,
        default = 500,
    )

    parser.add_argument(
        "--batch-size",
        type = int,
        default = 100,
    )

    parser.add_argument(
        "--delay",
        type = float,
        default = 0.2,
    )

    args = parser.parse_args()

    if args.transactions < 1:
        parser.error("transactions must be positive")

    if not 1 <= args.batch_size <= 1000:
        parser.error("batch size must be between 1 and 1000")

    if args.delay < 0:
        parser.error("delay cannot be negative")

    run_id = uuid.uuid4().hex[:8]

    df = generate_transactions(
        n_transactions = args.transactions,
        n_accounts = 60,
        seed = 45,
        split = f"demo_{run_id}",
    )

    fields = [
       "transaction_id",
        "account_id",
        "merchant_id",
        "device_id",
        "amount",
        "timestamp",       
    ]

    with httpx.Client(
        base_url = "http://127.0.0.1:8000",
        timeout = 60.0,
    ) as client:

        # Ensure our simulated transactions arrie after the 
        # most recent persisted transaction

        response = client.get(
            "/transactions",
            params = {"limit": 1},
        )

        response.raise_for_status()

        existing = response.json()

        base = pd.Timestamp.now(tz="UTC").normalize()

        if existing:
            last_timestamp = pd.Timestamp(
                existing[0]["timestamp"]
            )
            base = max(
                base,
                last_timestamp.normalize()
                + pd.Timedelta(days=1),
            )

        original = pd.to_datetime(
            df["timestamp"],
            utc=True,
        )

        offsets = (
            original - original.min().normalize()
        )

        df["timestamp"] = [
            timestamp.isoformat()
            for timestamp in base + offsets
        ]

        records = df[fields].to_dict(
            orient="records"
        )

        processed = 0
        flagged = 0

        start = time.perf_counter()

        print("\nFraudGraph Transaction Replay")
        print("-" * 50)

        for i in range(
            0,
            len(records),
            args.batch_size
        ):
            batch = records[i:i + args.batch_size]

            response = client.post(
                "/transactions/batch",
                json = {"transactions": batch},
            )

            response.raise_for_status()

            result = response.json()

            processed += result["processed"]
            flagged += result["flagged"]

            print(
                f"Processed: {processed}/{len(records)} | "
                f"Flagged: {flagged}"
            )

            if i + args.batch_size < len(records):
                time.sleep(args.delay)

        elapsed = time.perf_counter() - start

        print("\nReplay Results")
        print("-" * 50)

        print(f"Processed: {processed}")
        print(f"Flagged: {flagged}")
        print(f"Elapsed time: {elapsed:.2f}s")

        print(
            f"Throughput: "
            f"{processed / elapsed:.2f} transactions/sec"
        )


if __name__ == "__main__":
    main()