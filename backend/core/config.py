from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any
import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _load_yaml_config() -> dict[str, Any]:
    config_path = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "Travel-Made-Easy API"
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")

    # API Keys
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    gplaces_api_key: str = Field(default="", alias="GPLACES_API_KEY")
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")
    openweathermap_api_key: str = Field(default="", alias="OPENWEATHERMAP_API_KEY")
    exchange_rate_api_key: str = Field(default="", alias="EXCHANGE_RATE_API_KEY")

    # LLM routing & limits
    primary_llm_provider: str = Field(default="openai", alias="PRIMARY_LLM_PROVIDER")
    fallback_llm_provider: str = Field(default="groq", alias="FALLBACK_LLM_PROVIDER")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    groq_model: str = Field(default="llama-3.1-8b-instant", alias="GROQ_MODEL")
    critic_model: str = Field(default="gpt-4o-mini", alias="CRITIC_MODEL")
    max_query_length: int = Field(default=1500, alias="MAX_QUERY_LENGTH")
    agent_recursion_limit: int = Field(default=10, alias="AGENT_RECURSION_LIMIT")

    # Database (Postgres in prod/Docker, SQLite fallback locally)
    database_url: str = Field(
        default="sqlite:///./travel_made_easy.db",
        alias="DATABASE_URL",
    )

    # Redis (empty string uses in-memory fallback for local dev/tests)
    redis_url: str = Field(default="", alias="REDIS_URL")
    cache_ttl_weather: int = 1800        # 30 minutes
    cache_ttl_currency: int = 21600      # 6 hours
    cache_ttl_places: int = 86400        # 24 hours
    cache_ttl_plan: int = 3600           # 1 hour

    # Kafka / Redpanda (empty string uses in-memory async event bus locally)
    kafka_bootstrap_servers: str = Field(default="", alias="KAFKA_BOOTSTRAP_SERVERS")
    kafka_topic_trip_requests: str = "trip.requests"
    kafka_topic_trip_events: str = "trip.events"
    kafka_topic_alerts: str = "alerts.monitoring"
    kafka_topic_analytics: str = "analytics.usage"
    kafka_topic_trip_dlq: str = "trip.dlq"
    kafka_topic_notifications_dlq: str = "notifications.dlq"

    # Rate Limiting
    rate_limit_requests_per_minute: int = Field(default=10, alias="RATE_LIMIT_PER_MINUTE")

    # Notifications (Mailpit in Docker, SMTP in prod)
    smtp_host: str = Field(default="localhost", alias="SMTP_HOST")
    smtp_port: int = Field(default=1025, alias="SMTP_PORT")
    smtp_username: str = Field(default="", alias="SMTP_USERNAME")
    smtp_password: str = Field(default="", alias="SMTP_PASSWORD")
    smtp_from_email: str = Field(default="noreply@travel-made-easy.local", alias="SMTP_FROM_EMAIL")
    smtp_use_tls: bool = Field(default=False, alias="SMTP_USE_TLS")

    # Proactive Watcher
    watcher_interval_seconds: int = Field(default=300, alias="WATCHER_INTERVAL_SECONDS")

    def model_post_init(self, __context: Any) -> None:
        if self.database_url.startswith("postgres://"):
            self.database_url = self.database_url.replace("postgres://", "postgresql://", 1)
        yaml_cfg = _load_yaml_config().get("llm", {})
        if not self.openai_model and "openai" in yaml_cfg:
            self.openai_model = yaml_cfg["openai"].get("model_name", "gpt-4o-mini")
        if not self.groq_model and "groq" in yaml_cfg:
            self.groq_model = yaml_cfg["groq"].get("model_name", "llama-3.1-8b-instant")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
