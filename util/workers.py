"""Multiprocessing workers for key and z-vector batches.

Extracted from the upstream DOME.py; the code is unchanged.
"""

from torch.multiprocessing import Queue, Process
from typing import Callable, Dict, List, Tuple, Optional, Any
from util import nethook
import time
import torch

from util.editor import T5DocIDDOME
from util.hparams import T5DocIDEditHyperParams
from util.model import ModelAndTokenizer




# ============================================================
# MULTIPROCESSING WORKER FUNCTIONS
# ============================================================

def layer_keys_targets_worker(
        gpu_id: int,
        process_id: int,
        input_queue: Queue,
        output_queue: Queue,
        model_state_dict: Dict,
        tokenizer_config: Dict,
        hparams: T5DocIDEditHyperParams,
        id_num: int,
        target_layer: int
):
    """
    Worker process for computing layer keys and targets in parallel.

    This worker:
    - Reconstructs model on assigned GPU
    - Processes batches of edit targets
    - Extracts FFN inputs (keys) and target layer outputs
    - Returns results as NumPy arrays to reduce IPC overhead

    Performance optimizations:
    - Batch processing to maximize GPU utilization
    - Mixed precision (bfloat16/float16) for faster computation
    - Minimal data transfer between processes
    - Dynamic d_ff detection for model compatibility

    Args:
        gpu_id: CUDA device ID to use
        process_id: Worker process identifier
        input_queue: Queue for receiving tasks
        output_queue: Queue for sending results
        model_state_dict: Model weights (CPU)
        tokenizer_config: Tokenizer configuration
        hparams: Hyperparameters
        id_num: Number of DocID tokens
        target_layer: Target layer for output extraction
    """
    import traceback
    import numpy as np

    try:
        init_start = time.time()
        torch.cuda.set_device(gpu_id)
        device = f"cuda:{gpu_id}"

        # Enable low-level acceleration
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        # Reconstruct model and tokenizer
        model_init_start = time.time()
        mt_worker = ModelAndTokenizer(
            model_name=tokenizer_config['model_name'],
            id_num=id_num,
            epoch_path=None
        )

        # Load weights to GPU
        state_dict_gpu = {}
        for k, v in model_state_dict.items():
            state_dict_gpu[k] = v.to(device) if isinstance(v, torch.Tensor) else v
        mt_worker.model.load_state_dict(state_dict_gpu, strict=True)
        mt_worker.model.eval()

        DOME_worker = T5DocIDDOME(hparams)
        model_init_time = time.time() - model_init_start

        # Module name templates
        wo_name_tmpl = "decoder.block.{}.layer.2.DenseReluDense.wo"
        tgt_mod_tmpl = hparams.decoder_module_tmp

        # Automatic mixed precision
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        init_total_time = time.time() - init_start
        print(f"[Process {process_id}] Initialization complete: {init_total_time:.3f}s "
              f"(model loading: {model_init_time:.3f}s)")

        while True:
            task = input_queue.get()
            if task is None:
                break

            task_id, layer, position, batch_items = task
            batch_start = time.time()

            try:
                model = mt_worker.model
                tokenizer = mt_worker.tokenizer

                wo_layer_name = wo_name_tmpl.format(layer)
                target_module_name = tgt_mod_tmpl.format(target_layer)

                # Dynamic d_ff detection (critical fix for different T5 variants)
                config_start = time.time()
                d_ff = getattr(model.config, "d_ff", None)
                if d_ff is None:
                    # Infer from wo weight shape: wo.weight.shape = [d_model, d_ff]
                    wo_w = nethook.get_parameter(model, f"{wo_layer_name}.weight")
                    d_ff = int(wo_w.shape[1])
                config_time = time.time() - config_start

                # Prepare batch data
                prep_start = time.time()
                orig_idx_list = [orig for (orig, _) in batch_items]
                batch_targets = [t for _, t in batch_items]
                batch_queries = [t["query"] for t in batch_targets]
                prep_time = time.time() - prep_start

                # Encode queries (fixed: removed non_blocking keyword)
                encode_start = time.time()
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=amp_dtype):
                    enc = tokenizer(
                        batch_queries,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512
                    ).to(model.device)
                encode_time = time.time() - encode_start

                # Prepare decoder inputs
                decoder_prep_start = time.time()

                def _build_same_position_decoder_batch(batch_targets, position, tokenizer, mt, device):
                    """Build decoder inputs with identical positions."""
                    tokens = []
                    start_tok = mt.model.config.decoder_start_token_id or tokenizer.pad_token_id
                    for t in batch_targets:
                        full_docids = t.get("full_target_docids", [])
                        seq = [start_tok]
                        for j in range(position):
                            if j < len(full_docids):
                                tok = tokenizer.convert_tokens_to_ids(f"${full_docids[j]}$")
                                if tok == tokenizer.unk_token_id:
                                    tok = mt.docid_token_ids[0].item()
                            else:
                                tok = mt.docid_token_ids[0].item()
                            seq.append(tok)
                        tokens.append(torch.tensor(seq, device=device))
                    return torch.stack(tokens) if tokens else torch.empty(0, device=device)

                dec_inp = _build_same_position_decoder_batch(
                    batch_targets, position, tokenizer, mt_worker, model.device
                )
                decoder_prep_time = time.time() - decoder_prep_start

                # Forward pass with tracing
                forward_start = time.time()
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=amp_dtype):
                    with nethook.TraceDict(
                            module=model,
                            layers=[wo_layer_name, target_module_name],
                            retain_input=True,
                            retain_output=True,
                    ) as tr:
                        _ = model(
                            input_ids=enc["input_ids"],
                            attention_mask=enc["attention_mask"],
                            decoder_input_ids=dec_inp
                        )
                forward_time = time.time() - forward_start

                # Extract features
                extract_start = time.time()
                # Extract FFN input (K, shape [B, d_ff])
                if wo_layer_name in tr:
                    wo_in = tr[wo_layer_name].input
                    wo_t = wo_in[0] if isinstance(wo_in, (tuple, list)) else wo_in  # [B, L, d_ff]
                    pos_idx = position + 1
                    if wo_t.ndim == 3:
                        if pos_idx < wo_t.shape[1]:
                            K = wo_t[:, pos_idx, :].detach()
                        else:
                            K = wo_t[:, -1, :].detach()
                    else:
                        # Fallback for unexpected shapes
                        K = torch.zeros(len(batch_items), d_ff, device=model.device)
                else:
                    K = torch.zeros(len(batch_items), d_ff, device=model.device)

                # Target layer output at last position (R, shape [B, d_model])
                d_model = model.config.d_model
                if target_module_name in tr:
                    tout = tr[target_module_name].output
                    tt = tout[0] if isinstance(tout, (tuple, list)) else tout  # [B, L, d_model]
                    if tt.ndim == 3:
                        R = tt[:, -1, :].detach()
                    else:
                        R = torch.zeros(len(batch_items), d_model, device=model.device)
                else:
                    R = torch.zeros(len(batch_items), d_model, device=model.device)
                extract_time = time.time() - extract_start

                # Convert and send results
                output_start = time.time()
                output_queue.put({
                    "task_id": task_id,
                    "process_id": process_id,
                    "orig_idx": np.asarray(orig_idx_list, dtype=np.int32),
                    "K": K.to("cpu", dtype=torch.float32).contiguous().numpy(),
                    "R": R.to("cpu", dtype=torch.float32).contiguous().numpy(),
                })
                output_time = time.time() - output_start

                batch_total_time = time.time() - batch_start

                # Report timing breakdown
                print(f"[Process {process_id}] Task {task_id} complete (batch_size={len(batch_items)}):")
                print(f"  Config retrieval: {config_time:.3f}s")
                print(f"  Data preparation: {prep_time:.3f}s")
                print(f"  Encoding: {encode_time:.3f}s")
                print(f"  Decoder prep: {decoder_prep_time:.3f}s")
                print(f"  Forward pass: {forward_time:.3f}s")
                print(f"  Feature extraction: {extract_time:.3f}s")
                print(f"  Result output: {output_time:.3f}s")
                print(f"  Batch total: {batch_total_time:.3f}s")
                print("-" * 50)

            except Exception as e:
                traceback.print_exc()
                output_queue.put({"task_id": task_id, "error": str(e), "process_id": process_id})

    except Exception:
        traceback.print_exc()
    finally:
        try:
            output_queue.put({"task_id": None, "process_id": process_id, "done": True})
        except Exception:
            pass



def z_vector_worker(
        gpu_id: int,
        process_id: int,
        input_queue: Queue,
        output_queue: Queue,
        model_state_dict: Dict,
        tokenizer_config: Dict,
        hparams: T5DocIDEditHyperParams,
        id_num: int
):
    """
    Worker process for computing z-vectors in parallel.

    Z-vectors represent the desired output changes for each edit target.
    This worker optimizes z-vectors through gradient descent.

    Args:
        gpu_id: CUDA device ID
        process_id: Worker identifier
        input_queue: Task queue
        output_queue: Result queue
        model_state_dict: Model weights
        tokenizer_config: Tokenizer configuration
        hparams: Hyperparameters
        id_num: Number of DocID tokens
    """
    try:
        # Set CUDA device
        torch.cuda.set_device(gpu_id)
        device = f"cuda:{gpu_id}"

        # Reconstruct model
        mt_worker = ModelAndTokenizer(
            model_name=tokenizer_config['model_name'],
            id_num=id_num,
            epoch_path=None
        )

        # Load model state
        state_dict_gpu = {}
        for key, value in model_state_dict.items():
            if isinstance(value, torch.Tensor):
                state_dict_gpu[key] = value.to(device)
            else:
                state_dict_gpu[key] = value

        mt_worker.model.load_state_dict(state_dict_gpu)
        mt_worker.model.eval()

        # Create DOME instance
        DOME_worker = T5DocIDDOME(hparams)

        print(f"Worker {process_id} started on GPU {gpu_id}")

        while True:
            try:
                batch_data = input_queue.get(timeout=30)
                if batch_data is None:
                    break

                batch_idx, edit_targets_batch, target_layer, start = batch_data

                # Group by position to ensure consistent sequence lengths
                position_groups = DOME_worker._group_targets_by_position(edit_targets_batch)

                batch_results = []
                skip_indices = []

                for _position, _targets in position_groups.items():
                    batch_size = 128
                    for i in range(0, len(_targets), batch_size):
                        position = _position
                        targets = _targets[i:i + batch_size]

                        print(f"Process {process_id} processing position {position} "
                              f"batch with {len(targets)} targets")

                        # Batch compute z-vectors
                        z_vectors, skipped = DOME_worker._compute_z_vectors_batch(
                            mt_worker, targets, target_layer, position
                        )

                        # Collect results
                        for idx, (target, z_vector) in enumerate(zip(targets, z_vectors)):
                            if z_vector is not None:
                                global_idx = start + edit_targets_batch.index(target)
                                batch_results.append((global_idx, z_vector.detach().cpu().numpy()))

                # Return results
                output_queue.put({
                    'batch_idx': batch_idx,
                    'process_id': process_id,
                    'z_vectors': batch_results,
                    'skip_indices': skip_indices
                })

            except Exception as e:
                if "timeout" not in str(e).lower():
                    print(f"Worker {process_id} error: {e}")
                import traceback
                traceback.print_exc()
                break

    except Exception as e:
        print(f"Worker {process_id} initialization error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print(f"Worker {process_id} finished")
