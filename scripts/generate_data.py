from pathlib import Path

import pandas as pd

from app.data.generator import generate_transactions


def main():

    configurations = [
        ("train", 6000, 240, 42),
        ("validation", 1500, 60, 43),
        ("test", 1500, 60, 44),
    ]

    datasets = []

    for split, transactions, accounts, seed in configurations:

        df = generate_transactions(
            n_transactions=transactions,
            n_accounts=accounts,
            seed=seed,
            split=split,
        )

        datasets.append(df)

    dataset = pd.concat(datasets, ignore_index=True)

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "transactions.csv"

    dataset.to_csv(output_path, index=False)

    fraud_count = int(dataset["is_fraud"].sum())
    fraud_rate = dataset["is_fraud"].mean() * 100

    print("\nFraudGraph Dataset Summary")
    print("-" * 40)
    print(f"Total transactions: {len(dataset)}")
    print(f"Legitimate transactions: {len(dataset) - fraud_count}")
    print(f"Fraudulent transactions: {fraud_count}")
    print(f"Fraud rate: {fraud_rate:.2f}%")

    print("\nDataset splits:")
    print(dataset["split"].value_counts())

    print("\nSample transactions:")
    print(dataset.head())

    print(f"\nDataset saved to: {output_path}")


if __name__ == "__main__":
    main()