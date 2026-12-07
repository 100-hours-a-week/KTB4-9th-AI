from functools import lru_cache
from urllib.parse import quote

from dotenv import load_dotenv
from pydantic import BaseModel, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = ".env"

load_dotenv(ENV_FILE, override=False)


class LLMModels(BaseModel):
    generate_problem: str = "gemini-3.8-flash"
    check_contradiction: str = "gemini-3.8-flash"
    generate_ref_code: str = "gemini-3.5-flash-lite"
    generate_nl_keyword: str = "gemini-3.5-flash-lite"
    generate_testcase: str = "gemini-3.5-flash-lite"
    generate_solution_code: str = "gemini-3.5-flash-lite"
    generate_battle_problem: str = "gemini-3.5-flash-lite"
    evaluation_nl_solution: str = "gemini-3.5-flash-lite"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, extra="ignore", env_nested_delimiter="__"
    )

    db_host: str = "localhost"
    db_port: int = 5432
    db_user: str = "cosmos"
    db_password: str = ""
    db_name: str = "cosmos"

    db_echo: bool = False
    db_pool_size: int = 5
    db_max_overflow: int = 5

    @property
    def db_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    gemini_api_key: str | None = None

    llm_models: LLMModels = LLMModels()

    # 로컬 모델 서버 (vLLM, OpenAI 호환).
    # 평가와 배치 생성에서 쓴다. URL에 /v1은 붙이지 않는다
    vllm_url: str | None = None
    vllm_api_key: str | None = None

    # 배치 생성 노드가 부를 vLLM 모델 이름. 비어 있으면 배치도 Gemini를 쓴다
    batch_local_model: str | None = None
    # 재시도해도 실패하면 Gemini로 다시 만든다
    batch_local_fallback: bool = True
    batch_local_timeout_s: float = 180  # 시도 한 번의 상한
    # True/False면 enable_thinking으로 보낸다. None이면 모델 기본값
    batch_local_thinking: bool | None = None

    # 관리자 API 인증 토큰. 비어 있으면 관리자 API를 전부 거절한다
    admin_token: SecretStr | None = None

    # Langfuse (LLM 관측성 및 프롬프트 트레이싱).
    # 비어 있으면 트레이스 수집을 건너뛰고 정상 동작한다.
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://jp.cloud.langfuse.com"

    backend_url: str = "http://localhost:8080"

    judge0_url: str = "http://localhost:2358"

    mock_llm: bool = False

    batch_enabled: bool = False
    batch_timezone: str = "Asia/Seoul"
    batch_concurrency: int = 5
    # RabbitMQ 접속 정보. 로컬은 docker/docker-compose.yml의 값을 쓴다
    rabbitmq_host: str = "localhost"
    rabbitmq_port: int = 5672
    rabbitmq_username: str = "cosmos"
    rabbitmq_password: SecretStr = SecretStr("")
    rabbitmq_vhost: str = "/"
    # 관리형 RabbitMQ는 TLS만 받는 경우가 많다. 포트가 5671이면 True
    rabbitmq_use_tls: bool = False

    @property
    def rabbitmq_url(self) -> str:
        scheme = "amqps" if self.rabbitmq_use_tls else "amqp"
        user = quote(self.rabbitmq_username, safe="")
        password = quote(self.rabbitmq_password.get_secret_value(), safe="")
        # vhost의 "/"를 인코딩해야 URL 경로로 쪼개지지 않는다
        vhost = quote(self.rabbitmq_vhost, safe="")
        return (
            f"{scheme}://{user}:{password}"
            f"@{self.rabbitmq_host}:{self.rabbitmq_port}/{vhost}"
        )

    # 자연어 풀이 채점 큐 소비자. True인 서버만 큐에서 꺼낸다
    evaluation_mq_enabled: bool = False
    # 큐 이름과 옵션(TTL, DLX)은 백엔드가 선언한다. 여기서는 구독만 한다
    evaluation_mq_request_queue: str = "evaluation.request"
    evaluation_mq_result_queue: str = "evaluation.result"
    # 한 번에 쥐는 메시지 수 = 동시 처리 수. 백엔드와 합의한 시작값이고
    # 분당 호출 한도는 별도의 속도 제한이 맡는다. 부하 테스트로 확정한다
    evaluation_mq_prefetch: int = 5

    log_level: str = "INFO"

    # AWS SSM Parameter Store 모델 버전 설정 (Dev: us-west-2, Prod: ap-northeast-2)
    ssm_model_version_param: str | None = None
    aws_region: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
