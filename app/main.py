from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from app.api.schemas import (
    TransactionInput,
    TransactionBatch,
)

from app.database import (
    TransactionStore,
    TransactionConflictError,
)

from app.services.inference import FraudInferenceService


def create_app(
    db_path: str = "data/fraudgraph.db",
    model_path: str = "artifacts/gnn_model.pt",
    inference_service=None,
):

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        app.state.store = TransactionStore(db_path)

        app.state.inference = (
            inference_service
            if inference_service is not None
            else FraudInferenceService(model_path)
        )

        yield

    app = FastAPI(
        title="FraudGraph API",
        description=(
            "Graph neural network-based "
            "financial transaction risk scoring"
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health():

        return {
            "status": "healthy",
            "model_loaded": True,
        }

    @app.post("/transactions", status_code=201)
    def submit_transaction(transaction: TransactionInput):

        try:

            results = app.state.store.submit(
                [transaction],
                app.state.inference,
            )

            return results[0]

        except TransactionConflictError as exc:

            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

    @app.post("/transactions/batch", status_code=201)
    def submit_batch(batch: TransactionBatch):

        try:

            results = app.state.store.submit(
                batch.transactions,
                app.state.inference,
            )

            return {
                "processed": len(results),
                "flagged": sum(
                    record["flagged"]
                    for record in results
                ),
                "transactions": results,
            }

        except TransactionConflictError as exc:

            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

    @app.get("/transactions")
    def get_transactions(
        limit: int = Query(default=100, ge=1, le=1000),
    ):

        return app.state.store.list_transactions(
            limit=limit
        )

    @app.get("/summary")
    def get_summary():

        return app.state.store.summary()

    return app


app = create_app()