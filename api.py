"""Prediction API: uvicorn api:app, then open http://localhost:8000/docs"""

import socket
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from trafficflow.serving import forecast_road, load_flow_model, load_travel_time_model

MODELS = Path(__file__).parent / "checkpoints"
models = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    models["travel"] = load_travel_time_model(MODELS / "api_bengaluru.pt")
    models["flow"] = load_flow_model(MODELS / "api_delhi.pt")
    yield
    models.clear()


app = FastAPI(
    title="Traffic prediction for Indian cities",
    version="1.0.0",
    description=(
        "Research project by Abhishek Kumar. Bengaluru travel times describe October to December "
        "2018. Delhi forecasts were trained on August 2024. Not for live navigation."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def name_the_server(request: Request, call_next):
    """Says which copy answered, to see requests being shared between several."""
    response = await call_next(request)
    response.headers["X-Served-By"] = socket.gethostname()
    return response


class TravelTime(BaseModel):
    origin: str
    destination: str
    hour: int
    minutes: float = Field(description="Estimated travel time")
    low: float = Field(description="Lower end of the 90% range")
    high: float = Field(description="Upper end of the 90% range")


class RoadHistory(BaseModel):
    last_reading: datetime = Field(
        description="Start of the newest hour, Delhi local time", examples=["2024-08-30T17:00:00"]
    )
    last_24_hours: list[Annotated[float, Field(ge=0, allow_inf_nan=False)]] = Field(
        min_length=24, max_length=24, description="Vehicles per hour, oldest first"
    )
    average: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The road's usual hourly count. If left out, the 24 hours are averaged.",
    )


class HourForecast(BaseModel):
    hour: datetime
    vehicles: float


def find_ward(name: str) -> int:
    names = models["travel"].model.wards.names
    matches = [i for i, ward in enumerate(names) if ward.casefold() == name.strip().casefold()]
    if not matches:
        raise HTTPException(404, f"No ward called {name!r}. See /bengaluru/wards for the list.")
    return matches[0]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/bengaluru/wards")
def wards() -> list[str]:
    """Names of the 198 wards."""
    return sorted(models["travel"].model.wards.names)


@app.get("/bengaluru/travel-time")
def travel_time(
    origin: Annotated[str, Query(examples=["Hudi"])],
    destination: Annotated[str, Query(examples=["Devasandra"])],
    hour: Annotated[int, Query(ge=0, le=23, description="Hour of departure")],
) -> TravelTime:
    """Travel time between two wards, with a 90% range."""
    start, end = find_ward(origin), find_ward(destination)
    if start == end:
        raise HTTPException(422, "Origin and destination must be different wards.")
    model, trip = models["travel"], np.array([[start, end]])
    low, high = (bound[0, hour] for bound in model.predict_range(trip))
    names = model.model.wards.names
    return TravelTime(
        origin=names[start],
        destination=names[end],
        hour=hour,
        minutes=round(float(model.predict(trip)[0, hour]), 1),
        low=round(float(low), 1),
        high=round(float(high), 1),
    )


@app.post("/delhi/forecast")
def forecast(road: RoadHistory) -> list[HourForecast]:
    """Vehicle counts on one road for the next three hours, from its last 24 hours."""
    newest = road.last_reading.replace(minute=0, second=0, microsecond=0, tzinfo=None)
    coming = [newest + timedelta(hours=h) for h in (1, 2, 3)]
    average = road.average or sum(road.last_24_hours) / 24
    values = forecast_road(
        models["flow"],
        road.last_24_hours,
        average,
        newest.hour,
        [time.weekday() >= 5 for time in coming],
    )
    return [HourForecast(hour=t, vehicles=round(v, 1)) for t, v in zip(coming, values)]
