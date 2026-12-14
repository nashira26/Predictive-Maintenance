"""Request and response models. Validation happens here, before the model sees anything."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pm.config import PLAUSIBLE_RANGES

R = PLAUSIBLE_RANGES


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "type": "M",
                "air_temp_k": 298.1,
                "process_temp_k": 308.6,
                "rotational_speed_rpm": 1551,
                "torque_nm": 42.8,
                "tool_wear_min": 108,
            }
        },
    )

    type: Literal["L", "M", "H"] = Field(description="Product quality variant: L, M or H")
    air_temp_k: float = Field(ge=R["air_temp_k"][0], le=R["air_temp_k"][1])
    process_temp_k: float = Field(ge=R["process_temp_k"][0], le=R["process_temp_k"][1])
    rotational_speed_rpm: float = Field(ge=R["rotational_speed_rpm"][0], le=R["rotational_speed_rpm"][1])
    torque_nm: float = Field(ge=R["torque_nm"][0], le=R["torque_nm"][1])
    tool_wear_min: float = Field(ge=R["tool_wear_min"][0], le=R["tool_wear_min"][1])

    @model_validator(mode="after")
    def process_not_below_air(self):
        if self.process_temp_k < self.air_temp_k:
            raise ValueError("process_temp_k must not be below air_temp_k")
        return self


class PredictResponse(BaseModel):
    failure_probability: float
    predicted_failure: bool
    threshold: float
    model_version: str
    out_of_training_range: list[str] = Field(
        description="Inputs outside the range seen in training; treat the prediction with caution"
    )
    request_id: str


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_version: str | None
    database: Literal["ok", "disabled", "error"]
    rows_written: int = Field(description="Prediction log rows written to the database since startup")
    rows_dropped: int = Field(description="Prediction log rows lost (queue full or failed writes) since startup")
    queue_size: int = Field(description="Prediction log rows waiting to be written")
