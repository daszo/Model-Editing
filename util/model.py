"""Model and tokenizer loading.

Extracted from the upstream DOME.py; the code is unchanged.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSeq2SeqLM
from typing import Callable, Dict, List, Tuple, Optional, Any
from util import nethook
import os
import torch




# ============================================================
# MODEL AND TOKENIZER WRAPPER
# ============================================================

class ModelAndTokenizer:
    """
    Wrapper for T5 model and tokenizer with DocID token support.

    Functionality:
    1. Automatically load T5 model and tokenizer
    2. Add DocID special tokens ($0$, $1$, ..., $N$)
    3. Compute model layer information
    4. Pre-compute DocID token IDs for fast access

    Attributes:
        model: T5 model instance
        tokenizer: T5 tokenizer instance
        id_num: Number of DocID tokens
        num_decoder_layers: Number of decoder layers
        docid_token_ids: Pre-computed DocID token IDs
    """

    def __init__(
            self,
            model_name: Optional[str] = None,
            model: Optional[AutoModelForSeq2SeqLM] = None,
            tokenizer: Optional[AutoTokenizer] = None,
            low_cpu_mem_usage: bool = False,
            torch_dtype: Optional[torch.dtype] = None,
            id_num: int = 64,
            epoch_path: Optional[str] = 'data/output/t5-large-rq-ckpts/34.pt',
    ):
        """
        Initialize model and tokenizer with DocID support.

        Args:
            model_name: HuggingFace model name or local path
            model: Pre-loaded model instance (optional)
            tokenizer: Pre-loaded tokenizer instance (optional)
            low_cpu_mem_usage: Whether to use low CPU memory mode
            torch_dtype: Data type for model weights
            id_num: Number of DocID tokens to add
            epoch_path: Path to pre-trained checkpoint (optional)
        """
        # Initialize tokenizer
        if tokenizer is None:
            assert model_name is not None, "Must provide model_name if tokenizer is None"
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            # Add DocID tokens
            for i in range(id_num):
                tokenizer.add_tokens([f"${i}$"])

        # Initialize model
        if model is None:
            assert model_name is not None, "Must provide model_name if model is None"
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                low_cpu_mem_usage=low_cpu_mem_usage,
                torch_dtype=torch_dtype
            )
            model.resize_token_embeddings(len(tokenizer))

            # Load pre-trained weights if available
            if epoch_path is not None and os.path.exists(epoch_path):
                print(f"Loading pretrained weights from {epoch_path}")
                model.load_state_dict(torch.load(epoch_path))
            elif epoch_path is not None:
                raise FileNotFoundError(
                    f"GR checkpoint not found: {epoch_path}\n"
                    f"DOME edits a GR model that was already trained on docIDs "
                    f"(GR/training.py). Editing the raw pretrained t5-large instead "
                    f"would make every reported number meaningless. Point "
                    f"--gr_checkpoint at a real checkpoint, or pass --gr_checkpoint '' "
                    f"to deliberately run without one."
                )

            # Freeze model and move to GPU
            nethook.set_requires_grad(False, model)
            model.eval().cuda()

        self.tokenizer = tokenizer
        self.model = model
        self.id_num = id_num

        # Calculate T5 model layer information
        if hasattr(model, "decoder") and hasattr(model.decoder, "block"):
            self.num_decoder_layers = len(list(model.decoder.block))
        else:
            self.num_decoder_layers = 0

        # Pre-compute DocID token IDs for fast access
        self.docid_token_ids = []
        for i in range(id_num):
            token_id = tokenizer.convert_tokens_to_ids(f"${i}$")
            self.docid_token_ids.append(token_id)
        self.docid_token_ids = torch.tensor(self.docid_token_ids)

    def __repr__(self):
        return (
            f"ModelAndTokenizer(model: {type(self.model).__name__} [T5-style, "
            f"{self.num_decoder_layers} decoder layers], "
            f"tokenizer: {type(self.tokenizer).__name__})"
        )
