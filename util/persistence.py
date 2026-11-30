"""Writing the edited model and its metadata.

Extracted from the upstream DOME.py; the code is unchanged.
"""

from pathlib import Path
import json
import pandas as pd
import sys
import time
import torch

from util.hparams import T5DocIDEditHyperParams




# ============================================================
# SAVING AND OUTPUT FUNCTIONS
# ============================================================

def save_edited_model(
        edited_model: torch.nn.Module,
        hparams: T5DocIDEditHyperParams,
        args,
        elapsed_time: float
):
    """
    Save edited model, hyperparameters, and metadata to disk.

    Creates directory structure:
    output_dir/
        {num_cases}cases/
            {checkpoint_id}/
                edited_t5_docid.pt       # Model weights
                t5_docid_edit_hparams.json  # Hyperparameters
                edit_metadata.json       # Metadata

    Args:
        edited_model: The edited PyTorch model
        hparams: Hyperparameters used for editing
        args: Command line arguments
        elapsed_time: Total editing time in seconds
    """
    print(f"\n{'=' * 70}")
    print(f"Saving Edited Model")
    print(f"{'=' * 70}")

    # Construct output directory path
    output_dir = Path(args.output_dir) / f"{args.num_cases}cases" / str(args.checkpoint_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir}")

    # ========================================
    # Save Model Weights
    # ========================================
    model_path = output_dir / "edited_t5_docid.pt"
    print(f"Saving model weights to: {model_path}")
    torch.save(edited_model.state_dict(), model_path)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"✓ Model saved ({model_size_mb:.1f} MB)")

    # ========================================
    # Save Hyperparameters
    # ========================================
    hparams_path = output_dir / "t5_docid_edit_hparams.json"
    print(f"Saving hyperparameters to: {hparams_path}")
    hparams.save(str(hparams_path))
    print(f"✓ Hyperparameters saved")

    # ========================================
    # Save Metadata
    # ========================================
    metadata = {
        "model_name": args.model_name,
        "num_cases": args.num_cases,
        "pseudo_num": args.pseudo_num,
        "layers_edited": args.layers,
        "id_num": args.id_num,
        "editing_time_seconds": elapsed_time,
        "editing_time_formatted": f"{elapsed_time:.2f}s",
        "timestamp": str(pd.Timestamp.now()) if 'pandas' in sys.modules else time.strftime("%Y-%m-%d %H:%M:%S"),
        "data_files": {
            "covariance": args.cov_data_file,
            "facts": args.fact_file,
            "documents": args.doc_file,
            "memory": args.mem_file,
        },
        "multiprocessing_enabled": args.use_multiprocessing,
    }

    metadata_path = output_dir / "edit_metadata.json"
    print(f"Saving metadata to: {metadata_path}")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved")

    print(f"\n{'=' * 70}")
    print(f"All outputs saved to: {output_dir}")
    print(f"{'=' * 70}\n")
