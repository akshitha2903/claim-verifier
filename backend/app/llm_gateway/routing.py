from dataclasses import dataclass

from app.core.config import Settings
from app.llm_gateway.schemas import TaskType


@dataclass(frozen=True)
class RouteTarget:
    provider: str
    model: str


@dataclass(frozen=True)
class RoutePlan:
    primary: RouteTarget
    secondary: RouteTarget | None = None


def _failover_target(settings: Settings, provider_field: str, model_field: str) -> RouteTarget | None:
    if not settings.gateway_failover_enabled:
        return None
    provider = getattr(settings, provider_field)
    model = getattr(settings, model_field)
    if not provider or not model:
        return None
    return RouteTarget(provider=provider, model=model)


def get_route(task_type: TaskType, settings: Settings) -> RoutePlan:
    routes: dict[TaskType, tuple[str, str, str, str]] = {
        TaskType.DECOMPOSE: (
            "decompose_provider",
            "decompose_model",
            "decompose_failover_provider",
            "decompose_failover_model",
        ),
        TaskType.VERIFY: (
            "verify_provider",
            "verify_model",
            "verify_failover_provider",
            "verify_failover_model",
        ),
        TaskType.ADJUDICATE: (
            "adjudicate_provider",
            "adjudicate_model",
            "adjudicate_failover_provider",
            "adjudicate_failover_model",
        ),
        TaskType.RETRIEVE: (
            "decompose_provider",
            "decompose_model",
            "decompose_failover_provider",
            "decompose_failover_model",
        ),
        TaskType.GATE: (
            "gate_provider",
            "gate_model",
            "gate_failover_provider",
            "gate_failover_model",
        ),
    }
    provider_field, model_field, fb_provider_field, fb_model_field = routes[task_type]
    primary = RouteTarget(
        provider=getattr(settings, provider_field),
        model=getattr(settings, model_field),
    )
    secondary = _failover_target(settings, fb_provider_field, fb_model_field)
    return RoutePlan(primary=primary, secondary=secondary)
