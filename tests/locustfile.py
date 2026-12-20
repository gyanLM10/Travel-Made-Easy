"""
Locust Load Testing Suite for Travel-Made-Easy FastAPI Backend.

Usage:
  locust -f tests/locustfile.py --headless -u 25 -r 5 -t 30s --host http://127.0.0.1:8000
"""

from __future__ import annotations

import random
from locust import HttpUser, between, task

SAMPLE_QUERIES = [
    "3-day trip to Paris with budget breakdown",
    "5-day Tokyo food and culture itinerary",
    "2-day weekend trip to Jaipur with heritage hotels",
    "4-day relaxing Bali beach and cafe itinerary",
    "4-day Rome and Florence art and history trip",
]


class TravelPlannerUser(HttpUser):
    wait_time = between(0.2, 1.0)

    @task(3)
    def health_check(self) -> None:
        self.client.get("/health", name="GET /health")

    @task(2)
    def submit_trip_async_ack(self) -> None:
        """Measures 202 Accepted request acknowledgement (enqueue) latency."""
        query = random.choice(SAMPLE_QUERIES)
        with self.client.post(
            "/api/v1/trips",
            json={"query": query, "user_id": "locust-user"},
            name="POST /api/v1/trips (202 Ack)",
            catch_response=True,
        ) as resp:
            if resp.status_code in (202, 429):
                resp.success()
            else:
                resp.failure(f"Unexpected status {resp.status_code}")
