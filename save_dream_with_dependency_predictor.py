from transformers import AutoModel, AutoTokenizer
from shared.dependency_predictor import DependencyPredictor
from dream.modeling_dream_with_predictor import DreamWithDependencyPredictor, DreamWithDependencyPredictorConfig

if __name__ == '__main__':
    dream_model = AutoModel.from_pretrained('Dream-org/Dream-v0-Instruct-7B', trust_remote_code=True)
    predictor = DependencyPredictor.from_pretrained('./predictor_step_25896.pt', dream_model.config)
    tokenizer = AutoTokenizer.from_pretrained('Dream-org/Dream-v0-Instruct-7B', trust_remote_code=True)
    config = DreamWithDependencyPredictorConfig.from_pretrained(
        'Dream-org/Dream-v0-Instruct-7B',
        trust_remote_code=True,
    )
    model = DreamWithDependencyPredictor(config, dream_model, predictor, tokenizer)
    model.save_pretrained('./my_dream_with_dependency_predictor')
