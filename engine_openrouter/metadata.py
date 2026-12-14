PROVIDER_NAME = "OpenRouter"
PROVIDER_HOMEPAGE = "https://openrouter.ai"
PLATFORM = "openrouter"
API_KEY_ENV_VAR = "OPENROUTER_API_KEY"
API_KEY_PATTERN = r"^sk-or-[A-Za-z0-9-]{20,}$"
# Where the service can be reached and paid for: "global" and/or "china".
SERVICE_REGIONS = ("global",)
# Two-letter ISO 3166-1 codes of countries OpenRouter refuses.
REFUSED_COUNTRIES = ()
