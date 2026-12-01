"""Environment-only credentials; no third-party packages required (Python 3.11+)."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit


class ConfigError(ValueError):
    pass


def load_env(path: Path):
    """Small dotenv reader: no shell expansion; existing environment takes priority."""
    if not path.exists():
        return
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if '=' not in line:
            raise ConfigError(f'{path.name}:{number}: expected KEY=VALUE')
        key, value = line.split('=', 1)
        key, value = key.strip(), value.strip()
        if not key.startswith('JUDGE_'):
            raise ConfigError(f'{path.name}:{number}: only JUDGE_* settings are accepted')
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def boolean(env, name, default):
    raw = env.get(name, str(default)).lower()
    if raw not in ('true', 'false'):
        raise ConfigError(f'{name} must be true or false')
    return raw == 'true'


def number(env, name, default, convert, lower, upper):
    try:
        value = convert(env.get(name, default))
    except (ValueError, TypeError):
        raise ConfigError(f'{name} must be numeric') from None
    if not lower <= value <= upper:
        raise ConfigError(f'{name} must be between {lower} and {upper}')
    return value


@dataclass(frozen=True, repr=False)
class Config:
    base_url: str
    model: str
    api_key: str
    timeout: float = 90
    retries: int = 2
    max_output_tokens: int = 3000
    token_parameter: str = 'max_tokens'
    json_mode: bool = True
    temperature: float | None = None
    review_passes: int = 1
    max_record_chars: int = 60000
    require_api_key: bool = True
    stream: bool = False
    thinking: str = ''
    use_system_proxy: bool = True

    def __repr__(self):
        return f'Config(model={self.model!r}, credentials=<redacted>)'

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        config = cls(
            base_url=env.get('JUDGE_BASE_URL', '').strip().rstrip('/'),
            model=env.get('JUDGE_MODEL', '').strip(), api_key=env.get('JUDGE_API_KEY', '').strip(),
            timeout=number(env, 'JUDGE_TIMEOUT_SECONDS', 90, float, 1, 600),
            retries=number(env, 'JUDGE_MAX_RETRIES', 2, int, 0, 5),
            max_output_tokens=number(env, 'JUDGE_MAX_OUTPUT_TOKENS', 3000, int, 128, 32000),
            token_parameter=env.get('JUDGE_TOKEN_PARAMETER', 'max_tokens'),
            json_mode=boolean(env, 'JUDGE_JSON_MODE', True),
            temperature=number(env, 'JUDGE_TEMPERATURE', 0, float, 0, 2) if env.get('JUDGE_TEMPERATURE', '').strip() else None,
            review_passes=number(env, 'JUDGE_REVIEW_PASSES', 1, int, 1, 3),
            max_record_chars=number(env, 'JUDGE_MAX_RECORD_CHARS', 60000, int, 100, 500000),
            require_api_key=boolean(env, 'JUDGE_REQUIRE_API_KEY', True))
        config = cls(**dict(vars(config), stream=boolean(env, 'JUDGE_STREAM', False), thinking=env.get('JUDGE_THINKING_MODE', ''), use_system_proxy=boolean(env,'JUDGE_USE_SYSTEM_PROXY',True)))
        if config.thinking not in ('', 'enabled', 'disabled'):
            raise ConfigError('JUDGE_THINKING_MODE must be empty, enabled or disabled')
        if config.token_parameter not in ('max_tokens', 'max_completion_tokens'):
            raise ConfigError('JUDGE_TOKEN_PARAMETER must be max_tokens or max_completion_tokens')
        return config

    def validate_api(self):
        if not self.base_url or not self.model:
            raise ConfigError('请填写 JUDGE_BASE_URL 和 JUDGE_MODEL')
        try:
            url = urlsplit(self.base_url)
            port = url.port
        except ValueError:
            raise ConfigError('JUDGE_BASE_URL is invalid') from None
        if (url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password
                or url.query or url.fragment):
            raise ConfigError('API URL must not contain credentials, query parameters or fragments')
        if url.scheme == 'http' and url.hostname not in ('127.0.0.1', 'localhost', '::1'):
            raise ConfigError('Remote API endpoints require HTTPS; HTTP is only allowed on loopback')
        if self.require_api_key and not self.api_key:
            raise ConfigError('请填写 JUDGE_API_KEY；本地无鉴权服务可设置 JUDGE_REQUIRE_API_KEY=false')

    @property
    def endpoint(self):
        return self.base_url if self.base_url.endswith('/chat/completions') else self.base_url + '/chat/completions'

    def public(self):
        return {k: v for k, v in vars(self).items() if k != 'api_key'}

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.public(), sort_keys=True).encode()).hexdigest()
