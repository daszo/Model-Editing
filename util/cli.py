"""Argument parsing and session initialization.

Extracted from the upstream DOME.py; the code is unchanged.
"""

import argparse
import torch.multiprocessing as mp

from util.editor import T5DocIDDOME
from util.hparams import T5DocIDEditHyperParams
from util.model import ModelAndTokenizer




# ============================================================
# COMMAND LINE ARGUMENT PARSING
# ============================================================

def parse_arguments():
    """
    Parse command line arguments for T5-DOME editing.

    Returns:
        argparse.Namespace: Parsed arguments with all configuration parameters
    """
    parser = argparse.ArgumentParser(
        description="T5-DOME for DocID Editing in Generative Retrieval",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # ========================================
    # Model Configuration
    # ========================================
    model_group = parser.add_argument_group('Model Configuration')
    model_group.add_argument(
        "--model_name",
        type=str,
        default="../huggingface/t5-large",
        help="T5 model name or local path"
    )
    model_group.add_argument(
        "--gr_checkpoint",
        type=str,
        default="data/output/t5-large-rq-ckpts/34.pt",
        help="Checkpoint of the GR model trained by GR/training.py. Pass '' to skip "
             "(only for debugging - editing an untrained model is not a valid run)."
    )
    model_group.add_argument(
        "--id_num",
        type=int,
        default=128,
        help="Number of DocID tokens (e.g., $0$, $1$, ..., $127$)"
    )

    # ========================================
    # Data Files
    # ========================================
    data_group = parser.add_argument_group('Data Files')
    data_group.add_argument(
        "--cov_data_file",
        type=str,
        default="Edit/data/query2docid_full_rq.json",
        help="JSON file for covariance matrix computation"
    )
    data_group.add_argument(
        "--fact_file",
        type=str,
        default="Edit/data/query2docid2_pseudo_rq.json",
        help="JSON file with pseudo query-to-DocID mappings"
    )
    data_group.add_argument(
        "--doc_file",
        type=str,
        default="Edit/data/mem2docid2_rq.json",
        help="JSON file with document-to-DocID mappings"
    )
    data_group.add_argument(
        "--mem_file",
        type=str,
        default="Edit/data/query2docid2_rq.json",
        help="JSON file with memory query-to-DocID mappings"
    )

    # ========================================
    # Output Configuration
    # ========================================
    output_group = parser.add_argument_group('Output Configuration')
    output_group.add_argument(
        "--output_dir",
        type=str,
        default="results/t5-large-rq-edit-ckpts/",
        help="Base directory for saving results"
    )
    output_group.add_argument(
        "--num_cases",
        type=int,
        default=500,
        help="Number of document cases to process"
    )
    output_group.add_argument(
        "--checkpoint_id",
        type=int,
        default=4,
        help="Checkpoint identifier for organizing outputs"
    )

    # ========================================
    # Editing Configuration
    # ========================================
    edit_group = parser.add_argument_group('Editing Configuration')
    edit_group.add_argument(
        "--layers",
        nargs="+",
        type=int,
        default=[14, 15, 16, 17, 18],
        help="List of decoder layer indices to edit"
    )
    edit_group.add_argument(
        "--pseudo_num",
        type=int,
        default=10,
        help="Number of pseudo examples per document"
    )

    # ========================================
    # Processing Configuration
    # ========================================
    proc_group = parser.add_argument_group('Processing Configuration')
    proc_group.add_argument(
        "--use_multiprocessing",
        action="store_true",
        default=True,
        help="Enable multiprocessing for parallel computation"
    )
    proc_group.add_argument(
        "--no_multiprocessing",
        dest="use_multiprocessing",
        action="store_false",
        help="Disable multiprocessing (use single process)"
    )

    # ========================================
    # Cache Management
    # ========================================
    add_cache_management_args(parser)

    return parser.parse_args()



def add_cache_management_args(parser):
    """
    Add cache management arguments to parser.

    Args:
        parser: ArgumentParser instance
    """
    cache_group = parser.add_argument_group('Cache Management')
    cache_group.add_argument(
        "--covariance_cache_dir",
        type=str,
        default="cache/covariance",
        help="Directory for caching covariance matrices"
    )
    cache_group.add_argument(
        "--clear_cache",
        action="store_true",
        help="Clear all cached covariance matrices and exit"
    )
    cache_group.add_argument(
        "--list_cache",
        action="store_true",
        help="List all cached covariance matrices and exit"
    )



# ============================================================
# INITIALIZATION FUNCTIONS
# ============================================================

def initialize_multiprocessing():
    """
    Initialize multiprocessing with spawn method for CUDA compatibility.

    The spawn method is necessary when using CUDA in multiprocessing
    to avoid issues with CUDA context inheritance.
    """
    try:
        mp.set_start_method('spawn', force=True)
        print("✓ Multiprocessing initialized with 'spawn' method")
    except RuntimeError as e:
        # Already set, this is fine
        print(f"Multiprocessing method already set: {e}")



def initialize_model(args):
    """
    Initialize T5 model and tokenizer with DocID token support.

    Args:
        args: Parsed command line arguments

    Returns:
        ModelAndTokenizer: Initialized model wrapper
    """
    print(f"\n{'=' * 70}")
    print(f"Initializing Model")
    print(f"{'=' * 70}")
    print(f"Model: {args.model_name}")
    print(f"DocID tokens: {args.id_num}")

    mt = ModelAndTokenizer(
        model_name=args.model_name,
        id_num=args.id_num,
        epoch_path=args.gr_checkpoint or None
    )

    print(f"✓ Model loaded successfully")
    print(f"  - Decoder layers: {mt.num_decoder_layers}")
    print(f"  - Vocabulary size: {len(mt.tokenizer)}")
    print(f"{'=' * 70}\n")

    return mt



def initialize_hyperparameters(args):
    """
    Initialize hyperparameters for T5-DOME editing.

    Args:
        args: Parsed command line arguments

    Returns:
        T5DocIDEditHyperParams: Configured hyperparameters
    """
    print(f"\n{'=' * 70}")
    print(f"Initializing Hyperparameters")
    print(f"{'=' * 70}")

    hparams = T5DocIDEditHyperParams(
        layers=args.layers,
        pseudo_num=args.pseudo_num,
        covariance_cache_dir=args.covariance_cache_dir
    )

    print(f"Editing layers: {hparams.layers}")
    print(f"Pseudo examples per doc: {hparams.pseudo_num}")
    print(f"Learning rate: {hparams.v_lr}")
    print(f"Gradient steps: {hparams.v_num_grad_steps}")
    print(f"{'=' * 70}\n")

    return hparams



# ============================================================
# CACHE MANAGEMENT
# ============================================================

def handle_cache_management(args):
    """
    Handle cache management operations (clear/list) and exit.

    Args:
        args: Parsed command line arguments
    """
    print(f"\n{'=' * 70}")
    print(f"Cache Management")
    print(f"{'=' * 70}\n")

    # Create temporary hyperparameters for cache manager
    hparams = T5DocIDEditHyperParams(
        layers=args.layers,
        covariance_cache_dir=args.covariance_cache_dir
    )
    editor = T5DocIDDOME(hparams)

    if args.clear_cache:
        print("Clearing all covariance cache...")
        editor.covariance_manager.clear_cache()
        print("✓ Cache cleared successfully!\n")

    if args.list_cache:
        print("Listing covariance cache...")
        editor.covariance_manager.list_cache()
        print()
