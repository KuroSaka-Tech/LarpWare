from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "*"

    enable_ip_whitelist: bool = False
    whitelisted_ips: str = "127.0.0.1,::1"
    enable_rate_limit: bool = True
    rate_limit_per_minute: int = 30

    db_path: str = "analysis_logs.db"
    vision_weights_path: str = "weights/vision_convnext_tiny.pth"
    text_weights_dir: str = "weights/text_distilbert"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    max_upload_mb: int = 100

    enable_fact_check: bool = True
    google_factcheck_api_key: str = ""
    factcheck_timeout_s: float = 6.0
    factcheck_min_words: int = 6
    factcheck_lang: str = ""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def whitelist_set(self) -> set[str]:
        return {ip.strip() for ip in self.whitelisted_ips.split(",") if ip.strip()}

    @property
    def cors_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
