"""Схемы Open Inference Protocol V2.

Схема запроса строится по сигнатуре модели: имя входа, форма, тип и число элементов
попадают в OpenAPI. Поэтому фаззер, который читает /openapi.json, видит ровно те
ограничения, которые сервис проверяет.
"""

import re
from math import prod
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, create_model, model_validator

from app.model import FP32_MAX, Model

Scalar = str | int | float | bool


class Strict(BaseModel):
    # strict: "1.5" и true не превращаются молча в числа.
    model_config = ConfigDict(strict=True, allow_inf_nan=False)


class ErrorResponse(BaseModel):
    error: str


class LiveResponse(BaseModel):
    live: bool


class ReadyResponse(BaseModel):
    live: bool
    ready: bool


class ModelReadyResponse(BaseModel):
    name: str
    ready: bool


class ServerMetadata(BaseModel):
    name: str
    version: str
    extensions: list[str]


class ModelList(BaseModel):
    models: list[str]


class TensorMetadata(BaseModel):
    name: str
    datatype: str
    shape: list[int]


class ModelMetadata(BaseModel):
    name: str
    versions: list[str]
    platform: str
    inputs: list[TensorMetadata]
    outputs: list[TensorMetadata]


class ResponseOutput(BaseModel):
    name: str
    shape: list[int]
    datatype: str
    data: list[float]


class InferenceResponse(BaseModel):
    model_name: str
    model_version: str
    id: str | None = None
    parameters: dict[str, Scalar] | None = None
    outputs: list[ResponseOutput]


def _array(item: Any, size: int) -> Any:
    # fail_fast: одна ошибка вместо сотен на каждый неверный элемент.
    return Annotated[list[item], Field(min_length=size, max_length=size, fail_fast=True)]


class ByEntity(Strict):
    """Запрос с признаками из базы: parameters.entity_id вместе с inputs или без них."""

    @model_validator(mode="after")
    def has_source(self):
        entity_id = (self.parameters or {}).get("entity_id")
        if entity_id is None and not self.inputs:
            raise ValueError("pass inputs or parameters.entity_id")
        if entity_id is not None and not (
            isinstance(entity_id, str) and re.fullmatch(r"[\w.-]{1,64}", entity_id)
        ):
            raise ValueError("parameters.entity_id must match [\\w.-]{1,64}")
        return self


def build_request_model(model: Model, by_entity: bool = False) -> tuple[type[BaseModel], dict]:
    shape = list(model.input.shape)
    number = Annotated[float, Field(ge=-FP32_MAX, le=FP32_MAX)]

    nested: Any = number
    for size in reversed(shape):
        nested = _array(nested, size)

    def check_shape(value: list[int]) -> list[int]:
        if value != shape:
            raise ValueError(f"expected shape {shape}")
        return value

    request_input = create_model(
        "RequestInput",
        __base__=Strict,
        name=Literal[model.input.name],
        shape=Annotated[
            list[int], AfterValidator(check_shape), Field(json_schema_extra={"enum": [shape]})
        ],
        datatype=Literal[model.input.datatype],
        parameters=(dict[str, Scalar] | None, None),
        data=Annotated[
            _array(number, prod(shape)) | nested,
            Field(description="Тензор в row-major: плоский список или вложенные списки."),
        ],
    )
    request_output = create_model(
        "RequestOutput",
        __base__=Strict,
        name=Literal[tuple(o.name for o in model.outputs)],
        parameters=(dict[str, Scalar] | None, None),
    )
    example = {
        "id": "42",
        "inputs": [
            {
                "name": model.input.name,
                "shape": shape,
                "datatype": model.input.datatype,
                "data": [0.0] * prod(shape),
            }
        ],
    }
    inputs = Annotated[list[request_input], Field(min_length=1, max_length=1)]
    return create_model(
        "InferenceRequest",
        __base__=ByEntity if by_entity else Strict,
        id=(str | None, None),
        parameters=(dict[str, Scalar] | None, None),
        inputs=(inputs | None, None) if by_entity else inputs,
        outputs=(list[request_output] | None, None),
    ), example
