import json

from pydantic import ValidationError

from app.schemas.tours import TourPlanRequest, TourPlanResponse
from app.services.llm import LLMService


TOUR_PLANNER_SYSTEM_PROMPT = (
    "You are Carvaan Agent's motorcycle tour planner for Pakistan. "
    "Return only valid JSON matching the requested schema. Make practical plans "
    "for real riders: safe daily distance, fuel availability, road fatigue, weather, "
    "mountain conditions, bike suitability, and backup options. Do not invent exact "
    "live weather, live road closures, hotel availability, or prices."
)


class TourPlanFormatError(Exception):
    pass


class TourPlannerService:
    def __init__(self, llm_service: LLMService) -> None:
        self._llm_service = llm_service

    async def create_plan(self, request: TourPlanRequest) -> TourPlanResponse:
        raw_response = await self._llm_service.generate_response(
            [
                {
                    "role": "user",
                    "content": self._build_prompt(request),
                }
            ],
            system_prompt=TOUR_PLANNER_SYSTEM_PROMPT,
        )

        return self._parse_plan(raw_response)

    def _build_prompt(self, request: TourPlanRequest) -> str:
        payload = request.model_dump()
        schema = {
            "summary": "Short practical overview of the full tour.",
            "recommended_route": ["Major route segments in order."],
            "total_distance_km": "Approximate total distance as integer or null.",
            "difficulty": "easy | moderate | challenging",
            "daily_plan": [
                {
                    "day": "Integer day number.",
                    "route": "Start to end route for the day.",
                    "estimated_distance_km": "Integer or null.",
                    "estimated_ride_hours": "Number or null.",
                    "fuel_stops": ["Suggested fuel stops."],
                    "food_stops": ["Suggested meal/tea stops."],
                    "overnight_stop": "Suggested overnight stop or null.",
                    "road_notes": ["Road surface, traffic, altitude, timing notes."],
                    "safety_notes": ["Rider safety notes for this day."],
                }
            ],
            "packing_checklist": ["Tour-specific gear and documents."],
            "risk_notes": ["Risks, assumptions, and checks before departure."],
        }

        return (
            "Create a motorcycle tour plan from this request.\n\n"
            f"Request JSON:\n{json.dumps(payload, indent=2)}\n\n"
            "Return JSON only with this exact shape:\n"
            f"{json.dumps(schema, indent=2)}"
        )

    def _parse_plan(self, raw_response: str) -> TourPlanResponse:
        # LLMs often wrap JSON in markdown code fences — strip them before parsing.
        cleaned = raw_response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1]
            cleaned = cleaned.rsplit("```", 1)[0].strip()

        try:
            decoded = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise TourPlanFormatError("Tour planner returned non-JSON output.") from exc

        try:
            return TourPlanResponse.model_validate(decoded)
        except ValidationError as exc:
            raise TourPlanFormatError("Tour planner returned an invalid plan shape.") from exc
