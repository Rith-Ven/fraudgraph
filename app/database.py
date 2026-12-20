import sqlite3

from pathlib import Path
from contextlib import closing
from datetime import timezone

import pandas as pd

from app.graph.builder import build_transaction_graph


class TransactionConflictError(Exception):
    pass


class TransactionStore:

    def __init__(self, db_path: str):

        self.db_path = db_path

        Path(db_path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize()

    def connect(self):

        conn = sqlite3.connect(
            self.db_path,
            timeout=30,
        )

        conn.row_factory = sqlite3.Row

        return conn

    def initialize(self):

        with closing(self.connect()) as conn, conn:

            conn.execute("""
                CREATE TABLE IF NOT EXISTS transactions (
                    transaction_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    merchant_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    amount REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    flagged INTEGER NOT NULL
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp
                ON transactions(timestamp)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_flagged
                ON transactions(flagged)
            """)

    def submit(self, transactions, inference_service):

        new_records = []

        for transaction in transactions:

            record = transaction.model_dump()

            # Normalize timestamps to UTC.
            record["timestamp"] = (
                transaction.timestamp
                .astimezone(timezone.utc)
                .isoformat(timespec="microseconds")
            )

            new_records.append(record)

        new_records.sort(
            key=lambda r: (
                r["timestamp"],
                r["transaction_id"],
            )
        )

        new_ids = {
            record["transaction_id"]
            for record in new_records
        }

        if len(new_ids) != len(new_records):

            raise TransactionConflictError(
                "Duplicate transaction IDs in request"
            )

        with closing(self.connect()) as conn, conn:

            # Prevent concurrent writes from interfering
            # with graph construction and risk scoring.
            conn.execute("BEGIN IMMEDIATE")

            history = [
                dict(row)
                for row in conn.execute("""
                    SELECT *
                    FROM transactions
                    ORDER BY timestamp, transaction_id
                """)
            ]

            existing_ids = {
                row["transaction_id"]
                for row in history
            }

            if new_ids.intersection(existing_ids):

                raise TransactionConflictError(
                    "Transaction ID already exists"
                )

            # Require chronological ingestion.
            if history:

                last = history[-1]
                first = new_records[0]

                if (
                    first["timestamp"],
                    first["transaction_id"],
                ) <= (
                    last["timestamp"],
                    last["transaction_id"],
                ):

                    raise TransactionConflictError(
                        "Transactions must arrive in chronological order"
                    )

            # Combine historical and newly submitted transactions.
            df = pd.DataFrame(
                history + new_records
            )

            # Placeholder required by the existing graph builder.
            # This label is never used for inference.
            df["is_fraud"] = 0
            df["split"] = "live"

            graph = build_transaction_graph(df)

            scores = inference_service.score_graph(
                graph
            )

            score_lookup = {
                graph.nodes[node]["transaction_id"]:
                    float(scores[node])
                for node in graph.nodes()
            }

            for record in new_records:

                score = score_lookup[
                    record["transaction_id"]
                ]

                record["risk_score"] = score

                record["flagged"] = (
                    score >= inference_service.threshold
                )

            conn.executemany("""
                INSERT INTO transactions (
                    transaction_id,
                    account_id,
                    merchant_id,
                    device_id,
                    amount,
                    timestamp,
                    risk_score,
                    flagged
                )
                VALUES (
                    :transaction_id,
                    :account_id,
                    :merchant_id,
                    :device_id,
                    :amount,
                    :timestamp,
                    :risk_score,
                    :flagged
                )
            """, new_records)

        return new_records

    def list_transactions(self, limit: int = 100):

        with closing(self.connect()) as conn:

            rows = conn.execute("""
                SELECT *
                FROM transactions
                ORDER BY timestamp DESC, transaction_id DESC
                LIMIT ?
            """, (limit,)).fetchall()

            return [
                {
                    **dict(row),
                    "flagged": bool(row["flagged"]),
                }
                for row in rows
            ]

    def summary(self):

        with closing(self.connect()) as conn:

            row = conn.execute("""
                SELECT
                    COUNT(*) AS total_transactions,
                    COALESCE(SUM(flagged), 0)
                        AS flagged_transactions,
                    COALESCE(AVG(risk_score), 0)
                        AS average_risk_score
                FROM transactions
            """).fetchone()

            result = dict(row)

            total = result["total_transactions"]
            flagged = result["flagged_transactions"]

            result["flag_rate"] = (
                flagged / total if total else 0.0
            )

            return result