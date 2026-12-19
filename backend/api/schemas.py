from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class CreateTripRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1500)
    user_id: str = Field(default="anonymous", max_length=128)
    destination: str | None = Field(default=None, max_length=200)
    days: int | None = Field(default=None, ge=1, le=60)
    force_refresh: bool = False


class RefineTripRequest(BaseModel):
    feedback: str = Field(..., min_length=3, max_length=1000)
    user_id: str = Field(default="anonymous", max_length=128)


class TripResponse(BaseModel):
    id: str
    user_id: str
    query: str
    destination: str | None = None
    days: int | None = None
    status: str
    markdown_plan: str | None = None
    validation_report: dict[str, Any] | None = None
    confidence_score: int | None = None
    provider_used: str | None = None
    cache_hit: bool = False
    latency_ms: float | None = None
    share_slug: str
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None

    model_config = {"from_attributes": True}


class NotificationPreferenceRequest(BaseModel):
    user_id: str = Field(..., max_length=128)
    email: str | None = Field(default=None, max_length=255)
    webhook_url: str | None = Field(default=None, max_length=512)
    webhook_secret: str | None = Field(default=None, max_length=128)
    enable_email: bool = True
    enable_webhook: bool = False
    enable_in_app: bool = True
    enable_weather_alerts: bool = True
    enable_fx_alerts: bool = True


class NotificationPreferenceResponse(NotificationPreferenceRequest):
    id: str
    model_config = {"from_attributes": True}


class CreateWatchRequest(BaseModel):
    user_id: str = Field(default="anonymous", max_length=128)
    trip_id: str | None = None
    watch_type: Literal["weather", "fx"]
    target_city: str | None = Field(default=None, max_length=128)
    from_currency: str | None = Field(default=None, max_length=8)
    to_currency: str | None = Field(default=None, max_length=8)
    target_rate: float | None = Field(default=None, gt=0)


class WatchResponse(BaseModel):
    id: str
    trip_id: str | None = None
    user_id: str
    watch_type: str
    target_city: str | None = None
    from_currency: str | None = None
    to_currency: str | None = None
    target_rate: float | None = None
    is_active: bool
    last_checked_at: datetime | None = None
    last_triggered_at: datetime | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class NotificationLogResponse(BaseModel):
    id: str
    event_id: str
    trip_id: str | None = None
    user_id: str
    channel: str
    recipient: str
    subject: str
    status: str
    attempts: int
    error_message: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}
