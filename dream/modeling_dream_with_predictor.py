import json
import shutil
from pathlib import Path
from typing import Union, Optional, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from importlib import import_module
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PretrainedConfig, GenerationConfig
from transformers.utils import ModelOutput
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_rope_utils import rope_config_validation
from transformers.utils import logging


logger = logging.get_logger(__name__)
from .generation_utils import DreamWithDependencyPredictorGenerationMixin

try:
    from .dependency_predictor import DependencyPredictor
    from .model_utils import get_model_type
    # Import these directly so HuggingFace's trust_remote_code caching detects them
    # (HF only does shallow import analysis, not recursive)
    from .select_subset import select_subset  # noqa: F401
    from .explicit_tv import _top_p_logits, _top_k_logits  # noqa: F401
except ImportError:
    DependencyPredictor = import_module("shared.dependency_predictor").DependencyPredictor
    get_model_type = import_module("shared.model_utils").get_model_type
    select_subset = import_module("shared.select_subset").select_subset  # noqa: F401
    _explicit_tv = import_module("shared.explicit_tv")
    _top_p_logits = _explicit_tv._top_p_logits
    _top_k_logits = _explicit_tv._top_k_logits



class DreamWithDependencyPredictorConfig(PretrainedConfig):
    model_type = "Dream"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=151936,
        hidden_size=4096,
        intermediate_size=22016,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        hidden_act="silu",
        max_position_embeddings=32768,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=False,  # cache not used in diffusion
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        use_sliding_window=False,
        sliding_window=4096,
        max_window_layers=28,
        attention_dropout=0.0,
        # Note: These defaults are Dream-specific. When using LLaDA, pass the
        # correct token IDs from the base model config (e.g., mask_token_id=156895).
        # When loading from pretrained, these come from the saved config.json.
        mask_token_id=151666,
        pad_token_id=151643,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window if use_sliding_window else None
        self.max_window_layers = max_window_layers

        # for backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_dropout = attention_dropout
        # Validate the correctness of rotary position embeddings parameters
        # BC: if there is a 'type' field, move it to 'rope_type'.
        if self.rope_scaling is not None and "type" in self.rope_scaling:
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]
        rope_config_validation(self)
        
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.mask_token_id = mask_token_id
        self.pad_token_id = pad_token_id


class DreamWithDependencyPredictorPreTrainedModel(PreTrainedModel):
    config_class = DreamWithDependencyPredictorConfig


class DreamWithDependencyPredictor(DreamWithDependencyPredictorGenerationMixin, DreamWithDependencyPredictorPreTrainedModel):
    """
    Dream model with integrated dependency predictor for learned TV sampling.

    This class can be saved/loaded via HuggingFace's AutoModel API:
        model = DreamWithDependencyPredictor.from_pretrained(path)
        model.save_pretrained(output_dir)
    """

    # Class attributes to skip HF GenerationMixin check
    generate = None
    prepare_inputs_for_generation = None

    def __init__(
        self,
        config: DreamWithDependencyPredictorConfig,
        dream_model: nn.Module,
        predictor: DependencyPredictor,
        tokenizer=None,
    ):
        super().__init__(config)
        self.config = config
        self.dream_model = dream_model
        self.predictor = predictor
        self._tokenizer = tokenizer

    def set_tokenizer(self, tokenizer):
        """Set the tokenizer for generation."""
        self._tokenizer = tokenizer

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask=None,
        mask_positions=None,
        **kwargs,
    ):
        """
        Forward pass computing both logits and dependency predictions.

        Can be used for training the predictor.

        Returns:
            logits: [B, L, V] from Dream
            dep_matrix: [B, N, N] or [B, L, L] predicted dependencies
        """
        outputs = self.dream_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs,
        )

        logits = outputs.logits
        hidden_states = outputs.hidden_states[-1]

        dep_matrix = self.predictor(hidden_states, mask_positions)

        return logits, dep_matrix

    def to(self, *args, **kwargs):
        """Move model to device."""
        super().to(*args, **kwargs)
        self.dream_model = self.dream_model.to(*args, **kwargs)
        self.predictor = self.predictor.to(*args, **kwargs)
        return self

    def eval(self):
        """Set to eval mode."""
        super().eval()
        self.dream_model.eval()
        self.predictor.eval()
        return self

    def train(self, mode=True):
        """Set to train mode."""
        super().train(mode)
        self.dream_model.train(mode)
        self.predictor.train(mode)
        return self

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, Path],
        torch_dtype=None,
        device_map=None,
        trust_remote_code: bool = True,
        **kwargs,
    ):
        """
        Load a DreamWithDependencyPredictor from a saved directory.

        Args:
            pretrained_model_name_or_path: Path to saved model directory
            torch_dtype: Data type for model weights
            device_map: Device map for model parallelism
            trust_remote_code: Trust remote code for loading
        """
        path = Path(pretrained_model_name_or_path)

        # Try loading from config.json (new format) or predictor_config.json (old format)
        config_path = path / "config.json"
        predictor_config_path = path / "predictor_config.json"
        
        if not config_path.exists():
            raise ValueError(
                f"Not a valid DreamWithDependencyPredictor directory: {path}\n"
                "Use DreamWithDependencyPredictor(dream_model, predictor, tokenizer) to create from components."
            )

        with open(config_path, "r") as f:
            config_dict = json.load(f)

        # Check if this is the new format (has base_model in config.json)
        # or old format (base_model is in predictor_config.json)
        if "base_model" in config_dict:
            # New format
            base_model_id = config_dict["base_model"]
        elif predictor_config_path.exists():
            # Old format - read from predictor_config.json
            with open(predictor_config_path, "r") as f:
                predictor_config = json.load(f)
            base_model_id = predictor_config.get("base_model", "Dream-org/Dream-v0-Instruct-7B")
        else:
            raise ValueError(
                f"Cannot determine base model for {path}. "
                "Missing 'base_model' in config.json and no predictor_config.json found."
            )

        # Load base Dream model
        # Important: Load the base model's config first to ensure it uses the correct auto_map
        # (the base model has its own auto_map pointing to modeling_dream.py)
        from transformers import AutoConfig
        base_config = AutoConfig.from_pretrained(
            base_model_id,
            trust_remote_code=trust_remote_code,
        )
        config = DreamWithDependencyPredictorConfig.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=trust_remote_code
        )
        # Remove config from kwargs if present to avoid duplicate argument
        kwargs.pop("config", None)
        dream_model = AutoModel.from_pretrained(
            base_model_id,
            config=base_config,
            torch_dtype=torch_dtype or torch.bfloat16,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
        if getattr(config, "eos_token_id", None) is None:
            config.eos_token_id = getattr(dream_model.config, "eos_token_id", None)

        # Load predictor weights from saved directory
        predictor_file = path / "predictor.safetensors"
        if not predictor_file.exists():
            predictor_file = path / "predictor.pt"

        predictor = DependencyPredictor(config)

        if predictor_file.suffix == ".safetensors":
            from safetensors.torch import load_file
            state_dict = load_file(str(predictor_file))
        else:
            state_dict = torch.load(str(predictor_file), map_location="cpu")

        predictor.load_state_dict(state_dict)

        # Merge Q/K into single matrix while still in float32 to preserve precision
        predictor.merge()

        # Match predictor dtype and device to dream_model
        model_param = next(dream_model.parameters())
        predictor = predictor.to(device=model_param.device, dtype=model_param.dtype)

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_id, trust_remote_code=trust_remote_code
        )

        return cls(config, dream_model, predictor, tokenizer)

    def save_pretrained(self, save_directory: Union[str, Path]):
        """
        Save the model to a directory that can be loaded via AutoModel.from_pretrained.

        Creates:
            - config.json (with auto_map for HuggingFace AutoModel)
            - config.json (with auto_map for HuggingFace AutoModel)
            - predictor.safetensors (predictor weights)
            - Required Python files for trust_remote_code

        Args:
            save_directory: Directory to save to
        """
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Create our custom config that avoids the "model_type not recognized" error
        # by using our own model_type instead of inheriting "Dream" from base model
        custom_config = self.config
        custom_config.base_model = self.config._name_or_path

        custom_config.auto_map = {
            "AutoConfig": "modeling_dream_with_predictor.DreamWithDependencyPredictorConfig",
            "AutoModel": "modeling_dream_with_predictor.DreamWithDependencyPredictor",
        }
        custom_config.save_pretrained(save_dir)

        # Save predictor weights
        try:
            from safetensors.torch import save_file
            save_file(self.predictor.state_dict(), str(save_dir / "predictor.safetensors"))
        except ImportError:
            torch.save(self.predictor.state_dict(), save_dir / "predictor.pt")

        # Save tokenizer so AutoTokenizer.from_pretrained works
        if self._tokenizer is not None:
            self._tokenizer.save_pretrained(save_dir)

        # Copy required Python files for trust_remote_code
        src_dir = Path(__file__).parent

        # Local files for trust_remote_code
        local_files = [
            "modeling_dream_with_predictor.py",
            "generation_utils.py",
        ]

        for filename in local_files:
            src_file = src_dir / filename
            if src_file.exists():
                shutil.copy(src_file, save_dir / filename)

        # Copy shared modules into root so local imports work in saved artifact
        shared_dir = src_dir.parent / "shared"
        for filename in [
            "dependency_predictor.py",
            "explicit_tv.py",
            "select_subset.py",
            "model_utils.py",
        ]:
            src_file = shared_dir / filename
            if src_file.exists():
                shutil.copy(src_file, save_dir / filename)

        # Keep shared package too (useful for in-repo imports)
        shared_dest = save_dir / "shared"
        shared_dest.mkdir(parents=True, exist_ok=True)
        for filename in [
            "__init__.py",
            "dependency_predictor.py",
            "explicit_tv.py",
            "select_subset.py",
            "model_utils.py",
        ]:
            src_file = shared_dir / filename
            if src_file.exists():
                shutil.copy(src_file, shared_dest / filename)

        # Create __init__.py for the saved directory
        # Note: Build string dynamically to avoid static import analysis issues
        init_lines = [
            '"""Auto-generated for trust_remote_code loading."""',
            "from .modeling_dream_with_predictor import DreamWithDependencyPredictor, DreamWithDependencyPredictorConfig",
            "from .shared.dependency_predictor import DependencyPredictor",
            "from .shared.select_subset import select_subset",
            "from .shared.explicit_tv import _top_p_logits, _top_k_logits",
            "from .generation_utils import DreamWithDependencyPredictorGenerationMixin",
            "from .shared.model_utils import get_model_type, align_logits, forward_model",
        ]
        init_content = "\n".join(init_lines) + "\n"
        with open(save_dir / "__init__.py", "w") as f:
            f.write(init_content)

        print(f"Model saved to {save_dir}")
        print(f"Load with: AutoModel.from_pretrained('{save_dir}', trust_remote_code=True)")
