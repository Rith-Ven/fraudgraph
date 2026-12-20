from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    AwareDatetime,
)


class TransactionInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    transaction_id: str = Field(min_length=1, max_length=100)
    account_id: str = Field(min_length=1, max_length=100)
    merchant_id: str = Field(min_length=1, max_length=100)
    device_id: str = Field(min_length=1, max_length=100)

    amount: float = Field(ge=0, allow_inf_nan=False)

    timestamp: AwareDatetime


class TransactionBatch(BaseModel):

    transactions: list[TransactionInput] = Field(
        min_length=1,
        max_length=1000,
    )