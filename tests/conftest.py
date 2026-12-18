"""Make tests independent of the developer's local .env.

Environment variables take precedence over .env in pydantic-settings, so these
are set before `app.main` is imported by any test module.
"""

import os
import tempfile

_TEST_DIR = tempfile.mkdtemp(prefix="carvaan-tests-")

os.environ.update(
    {
        "ENVIRONMENT": "test",
        "LARAVEL_BASE_URL": "",
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "test-key",
        "DEEPSEEK_API_KEY": "",
        "LLM_FALLBACK_PROVIDER": "",
        "GOOGLE_MAPS_API_KEY": "test-key",
        "DATABASE_PATH": os.path.join(_TEST_DIR, "carvaan-test.db"),
        "KNOWLEDGE_DIR": os.path.join(_TEST_DIR, "no-knowledge"),
        "LOG_LEVEL": "WARNING",
        # Generous limits by default; limit tests set their own.
        "USER_MESSAGES_PER_MINUTE": "1000",
    }
)
