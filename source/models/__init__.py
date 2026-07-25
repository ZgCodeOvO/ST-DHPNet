from omegaconf import DictConfig
from .ST_DHPNet import STDHPNet


MODEL_REGISTRY = {
    "ST-DHPNet": STDHPNet,
}

def model_factory(config: DictConfig):
    model_name = config.model.name
    if model_name not in MODEL_REGISTRY:
        available_models = ", ".join(MODEL_REGISTRY)
        raise ValueError(
            f"Unknown model '{model_name}'. Available models: {available_models}"
        )
    return MODEL_REGISTRY[model_name](config).cuda()
