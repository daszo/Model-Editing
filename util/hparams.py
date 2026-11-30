"""Hyperparameters for DocID model editing.

Extracted from the upstream DOME.py; the code is unchanged.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional, Any
import json




# ============================================================
# CONFIGURATION CLASSES
# ============================================================

@dataclass
class T5DocIDEditHyperParams:
    """
    Hyperparameter configuration for T5-DOME DocID editing.

    Defines all parameters needed for the model editing process, including
    network structure, optimization parameters, and data parameters.

    Attributes:
        layers: List of decoder layer indices to edit
        decoder_module_tmp: Template path for T5 FFN output layer
        decoder_attn_module_tmp: Template path for T5 self-attention output layer
        v_loss_layer: Layer for loss computation (-1 = last layer)
        v_lr: Learning rate for z-vector optimization
        v_num_grad_steps: Number of gradient steps for z-vector optimization
        v_weight_decay: Weight decay coefficient
        clamp_norm_factor: Norm constraint factor for delta vectors
        kl_factor: Weight for KL divergence loss
        fact_token: Token position strategy for facts (default: "last")
        mom2_dataset: Dataset for covariance computation
        mom2_n_samples: Number of samples for covariance computation
        mom2_dtype: Data type for covariance matrix
        mom2_update_weight: Update weight for covariance matrix
        covariance_cache_dir: Directory for caching covariance matrices
        pseudo_num: Number of pseudo DocIDs
        z_vector_max: Maximum norm for z-vectors
        use_prob_threshold: Whether to use probability threshold
        preserve_lambda: MOSE weight on the preserved-key block of the
            Procrustes objective; scales mom2_update_weight
        mose_svd_reg: MOSE ridge added to M before the SVD, breaking ties
            toward the identity when M is rank-deficient
    """

    # Network structure parameters
    layers: List[int]

    # T5 module template paths
    decoder_module_tmp: str = "decoder.block.{}.layer.2.DenseReluDense.wo"
    decoder_attn_module_tmp: str = "decoder.block.{}.layer.0.SelfAttention.o"

    # Loss computation parameters
    v_loss_layer: int = -1
    v_lr: float = 0.5
    v_num_grad_steps: int = 300
    v_weight_decay: float = 0.2
    clamp_norm_factor: float = 1
    kl_factor: float = 0.0625

    # Fact token positioning strategy
    fact_token: str = "last"

    # Covariance matrix parameters
    mom2_dataset: str = "wikipedia"
    mom2_n_samples: int = 400000
    mom2_dtype: str = "float32"
    mom2_update_weight: float = 100
    covariance_cache_dir: str = "cache/covariance"

    # DocID-specific parameters
    pseudo_num: int = 10
    z_vector_max: int = 8000

    # Probability threshold parameters
    use_prob_threshold: bool = True
    prob_threshold: float = 0.3

    # MOSE parameters (multiplicative orthogonal update)
    preserve_lambda: float = 1.0
    mose_svd_reg: float = 0.0

    def save(self, save_path: str):
        """
        Save hyperparameter configuration to JSON file.

        Args:
            save_path: Path to save the configuration
        """
        with open(save_path, 'w') as f:
            json.dump(self.__dict__, f, indent=2)
        print(f"Hyperparameters saved to {save_path}")
