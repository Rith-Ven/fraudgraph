import numpy as np
import pandas as pd


def generate_transactions(
    n_transactions: int = 6000,
    n_accounts: int = 240,
    seed: int = 42,
    split: str = "train",
) -> pd.DataFrame:
    """Generate reproducible synthetic financial transactions."""

    if n_accounts < 20 or n_transactions < 1:
        raise ValueError("Invalid dataset size")

    rng = np.random.default_rng(seed)

    n_merchants = max(20, n_accounts // 3)
    n_devices = n_accounts + 20

    # Each account has a primary device and a spending profile.
    primary_devices = rng.integers(
        0, n_devices, size=n_accounts
    )

    spending_profiles = rng.lognormal(
        mean=3.5,
        sigma=0.6,
        size=n_accounts,
    )

    # Select accounts participating in simulated fraud rings.
    ring_accounts = rng.choice(
        n_accounts,
        size=max(8, n_accounts // 10),
        replace=False,
    )

    fraud_rings = np.array_split(ring_accounts, 4)

    # Accounts within a ring may use the same device.
    ring_devices = rng.choice(
        n_devices, size=4, replace=False
    )

    account_to_ring = {
        int(account): ring_index
        for ring_index, accounts in enumerate(fraud_rings)
        for account in accounts
    }

    transactions = []

    start_date = pd.Timestamp("2026-01-01")

    for i in range(n_transactions):

        account = int(rng.integers(0, n_accounts))
        merchant = int(rng.integers(0, n_merchants))

        in_ring = account in account_to_ring

        # Fraud is more frequent among ring accounts,
        # but ordinary accounts may also have fraud.
        fraud_probability = 0.48 if in_ring else 0.035

        is_fraud = int(rng.random() < fraud_probability)

        # Generate transaction amounts with overlapping
        # distributions for normal and fraudulent activity.
        amount = rng.lognormal(
            mean=np.log(spending_profiles[account]),
            sigma=0.8,
        )

        if is_fraud and rng.random() < 0.5:
            amount *= rng.uniform(1.2, 2.5)

        # Most transactions use the account's primary device.
        device = int(primary_devices[account])

        # Legitimate users can also use other devices.
        if rng.random() < 0.15:
            device = int(rng.integers(0, n_devices))

        # Simulate coordinated activity within fraud rings.
        if is_fraud and in_ring and rng.random() < 0.8:
            ring = account_to_ring[account]
            device = int(ring_devices[ring])

        # Generate a timestamp within a 30-day period.
        offset = int(rng.integers(0, 30 * 24 * 3600))

        timestamp = start_date + pd.Timedelta(
            seconds=offset
        )

        transactions.append({
            "transaction_id": f"{split}_TX{i:06d}",
            "account_id": f"{split}_ACC{account:04d}",
            "merchant_id": f"{split}_MER{merchant:04d}",
            "device_id": f"{split}_DEV{device:04d}",
            "amount": round(float(amount), 2),
            "timestamp": timestamp,
            "is_fraud": is_fraud,
            "split": split,
        })

    return (
        pd.DataFrame(transactions)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )