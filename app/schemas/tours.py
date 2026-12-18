from typing import Literal

from pydantic import BaseModel, Field, field_validator


Difficulty = Literal["easy", "moderate", "challenging"]
RidingStyle = Literal["relaxed", "balanced", "aggressive"]


class TourPlanRequest(BaseModel):
    start_city: str = Field(..., min_length=2, max_length=80)
    destination: str = Field(..., min_length=2, max_length=80)
    days: int = Field(..., ge=1, le=30)
    bike_type: str | None = Field(default=None, max_length=80)
    budget_pkr: int | None = Field(default=None, ge=0)
    riding_style: RidingStyle = "balanced"
    group_size: int = Field(default=1, ge=1, le=50)
    notes: str | None = Field(default=None, max_length=1000)

    @field_validator("start_city", "destination")
    @classmethod
    def required_text_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Value must not be blank.")
        return stripped

    @field_validator("bike_type", "notes")
    @classmethod
    def optional_text_must_have_text(cls, value: str | None) -> str | None:
        if value is None:
            return None

        stripped = value.strip()
        return stripped or None


class TourDayPlan(BaseModel):
    day: int = Field(..., ge=1)
    route: str = Field(..., min_length=1)
    estimated_distance_km: int | None = Field(default=None, ge=0)
    estimated_ride_hours: float | None = Field(default=None, ge=0)
    fuel_stops: list[str] = Field(default_factory=list)
    food_stops: list[str] = Field(default_factory=list)
    overnight_stop: str | None = None
    road_notes: list[str] = Field(default_factory=list)
    safety_notes: list[str] = Field(default_factory=list)


class TourPlanResponse(BaseModel):
    summary: str = Field(..., min_length=1)
    recommended_route: list[str] = Field(default_factory=list)
    total_distance_km: int | None = Field(default=None, ge=0)
    difficulty: Difficulty
    daily_plan: list[TourDayPlan] = Field(..., min_length=1)
    packing_checklist: list[str] = Field(default_factory=list)
    risk_notes: list[str] = Field(default_factory=list)
