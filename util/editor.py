"""The DOME editor: locate layers, optimize z-vectors, apply the additive update.

Extracted from the upstream DOME.py; the code is unchanged.
"""

from collections import defaultdict, OrderedDict, deque
from dsets import KnownsDataset
from typing import Callable, Dict, List, Tuple, Optional, Any
from util import nethook
import os
import re
import time
import torch
import torch.nn.functional as F

from util.covariance import CovarianceManager
from util.hparams import T5DocIDEditHyperParams
from util.model import ModelAndTokenizer




# ============================================================
# MAIN DOME EDITING CLASS
# ============================================================

class T5DocIDDOME:
    """
    T5-DOME implementation for generative retrieval DocID editing.

    Core functionality:
    1. Check model's current DocID generation capability
    2. Compute edit vectors for incorrect positions
    3. Apply model weight modifications
    4. Validate edit effectiveness

    The DOME algorithm works by:
    - Computing desired output representations (z-vectors)
    - Extracting key vectors from intermediate layers
    - Solving for optimal weight updates using covariance matrices
    - Applying updates layer by layer

    Attributes:
        hparams: Hyperparameter configuration
        cov_cache: In-memory cache for covariance matrices
        covariance_manager: Disk cache manager
        docid_z_cache: Cache for computed z-vectors
    """

    def __init__(self, hparams: T5DocIDEditHyperParams):
        """
        Initialize T5-DOME editor.

        Args:
            hparams: Hyperparameter configuration object
        """
        self.hparams = hparams
        self.cov_cache = {}  # In-memory covariance cache
        self.context_templates_cache = None  # Context template cache
        self.covariance_manager = CovarianceManager(hparams.covariance_cache_dir)
        self.docid_z_cache = defaultdict(list)  # Z-vector cache by (layer, docid, position)

    # ============================================================
    # TARGET GROUPING AND ORGANIZATION
    # ============================================================

    def _group_targets_by_position(self, edit_targets: List[Dict]) -> Dict[int, List[Dict]]:
        """
        Group edit targets by position and interleave by target_docid.

        This ensures that targets are processed in a round-robin fashion
        across different docids, which helps with cache efficiency and
        load balancing.

        Args:
            edit_targets: List of edit target dictionaries

        Returns:
            Dict mapping position to interleaved target list
        """
        position_groups = {}

        # First group by position
        for target in edit_targets:
            pos = target["position"]
            position_groups.setdefault(pos, []).append(target)

        # Interleave within each position group by docid
        for pos, group in position_groups.items():
            # Use OrderedDict to maintain docid order
            buckets = OrderedDict()
            for t in group:
                buckets.setdefault(t["target_docid"], deque()).append(t)

            interleaved = []
            remaining = sum(len(q) for q in buckets.values())

            # Round-robin: take one from each docid queue until all are empty
            while remaining:
                for q in buckets.values():
                    if q:
                        interleaved.append(q.popleft())
                        remaining -= 1

            position_groups[pos] = interleaved

        return position_groups

    # ============================================================
    # Z-VECTOR COMPUTATION AND OPTIMIZATION
    # ============================================================

    def _compute_z_vectors_batch(
            self,
            mt: ModelAndTokenizer,
            targets: List[Dict],
            target_layer: int,
            position: int
    ) -> Tuple[List[Optional[torch.Tensor]], List[int]]:
        """
        Batch compute z-vectors for targets at the same position.

        Uses annealed soft/hard label optimization:
        - Soft labels: Model's probability distribution
        - Hard labels: One-hot target
        - Annealing: Gradually increase hard label weight from 0.3 to 1.0

        Args:
            mt: Model and tokenizer wrapper
            targets: List of edit targets (same position)
            target_layer: Target layer index
            position: Current position

        Returns:
            Tuple of (z_vectors, skip_indices)
        """
        start_time = time.time()

        model = mt.model
        tokenizer = mt.tokenizer
        device = model.device
        batch_size = len(targets)

        # ============================================================
        # Phase 1: Initialization
        # ============================================================
        init_start = time.time()
        batch_deltas = torch.zeros(batch_size, model.config.d_model, requires_grad=True, device=device)
        batch_target_inits = [None] * batch_size
        batch_satisfied = [False] * batch_size
        optimizer = torch.optim.Adam([batch_deltas], lr=self.hparams.v_lr)
        print(f"[TIMER] Initialization: {time.time() - init_start:.4f}s")

        # ============================================================
        # Phase 2: Input Preparation
        # ============================================================
        prep_start = time.time()
        enc = self._prepare_batch_encoder_inputs(mt, targets)
        dec = self._prepare_batch_decoder_inputs(mt, targets, position)
        tgt_ids = self._get_batch_target_token_ids(mt, targets)  # [B]
        print(f"[TIMER] Input preparation: {time.time() - prep_start:.4f}s")

        # ============================================================
        # Phase 3: Cache Check
        # ============================================================
        cache_start = time.time()
        cache_hits = self._check_cache_for_same_docids(mt, targets, target_layer, batch_satisfied)
        final_z_vectors = [None] * batch_size
        for i, z in cache_hits.items():
            final_z_vectors[i] = z
        print(f"[TIMER] Cache check: {time.time() - cache_start:.4f}s, hits: {len(cache_hits)}")

        # ============================================================
        # Phase 4: Smart Caching (Encoder and Decoder Prefix)
        # ============================================================
        base_cache_start = time.time()
        cached_encoder_states = None
        target_layer_name = f"decoder.block.{target_layer}.layer.2.DenseReluDense"

        with torch.no_grad():
            encoder_outputs = model.encoder(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
            )
            cached_encoder_states = encoder_outputs.last_hidden_state.detach()
        print(f"[TIMER] Smart caching: {time.time() - base_cache_start:.4f}s")

        # Build decoder prefix cache
        prefix_past = None
        if cached_encoder_states is not None:
            from transformers.modeling_outputs import BaseModelOutput
            enc_out = BaseModelOutput(last_hidden_state=cached_encoder_states)
            prefix_past = self._build_decoder_past_prefix(
                model=model,
                encoder_outputs=enc_out,
                attention_mask=enc["attention_mask"],
                decoder_input_ids=dec[:, :-1],
            )

        # ============================================================
        # Phase 5: Training Loop with Annealed Labels
        # ============================================================
        training_start = time.time()
        forward_time = 0
        backward_time = 0
        validation_time = 0

        active_indices = [i for i in range(batch_size) if not batch_satisfied[i]]

        # Annealing parameters
        anneal_steps = 50
        initial_hard_weight = 0.3

        for step in range(self.hparams.v_num_grad_steps):
            if len(active_indices) == 0:
                break

            forward_start = time.time()

            def smart_edit_fn(cur_out, cur_layer):
                """Apply z-vector edits to target layer output."""
                if cur_layer == target_layer_name:
                    if isinstance(cur_out, (list, tuple)):
                        modified_out = list(cur_out)
                        original_hidden = modified_out[0]
                        for i in active_indices:
                            if batch_target_inits[i] is None:
                                batch_target_inits[i] = original_hidden[i, -1, :].clone()
                        modified_hidden = original_hidden.clone()
                        for i in active_indices:
                            if batch_target_inits[i] is not None:
                                modified_hidden[i, -1, :] = batch_target_inits[i] + batch_deltas[i]
                        modified_out[0] = modified_hidden
                        return type(cur_out)(modified_out)
                    else:
                        for i in active_indices:
                            if batch_target_inits[i] is None:
                                batch_target_inits[i] = cur_out[i, -1, :].clone()
                        modified_out = cur_out.clone()
                        for i in active_indices:
                            if batch_target_inits[i] is not None:
                                modified_out[i, -1, :] = batch_target_inits[i] + batch_deltas[i]
                        return modified_out
                return cur_out

            # Forward pass with cached encoder outputs
            from transformers.modeling_outputs import BaseModelOutput
            if cached_encoder_states is not None:
                encoder_outputs = BaseModelOutput(last_hidden_state=cached_encoder_states)
            else:
                encoder_outputs = None

            with nethook.TraceDict(
                    module=model,
                    layers=[target_layer_name],
                    retain_input=False,
                    retain_output=True,
                    edit_output=smart_edit_fn,
            ):
                outputs = model(
                    encoder_outputs=encoder_outputs,
                    input_ids=None if encoder_outputs is not None else enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    decoder_input_ids=dec[:, -1:],
                    use_cache=True,
                    past_key_values=prefix_past,
                    output_hidden_states=False,
                    output_attentions=False,
                )

            logits = outputs.logits
            last = logits[:, -1, :]  # [B, V]

            # ============================================================
            # Annealed Soft/Hard Label Construction
            # ============================================================
            loss_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
            loss_mask[active_indices] = True

            p = F.softmax(last, dim=-1)  # Soft labels from model output
            hard_q = torch.zeros_like(p)  # Hard one-hot labels
            hard_q.scatter_(1, tgt_ids.view(-1, 1), 1.0)

            # Compute annealing coefficient (linear schedule)
            alpha = min(initial_hard_weight + (1.0 - initial_hard_weight) * (step / anneal_steps), 1.0)
            soft_q = (1.0 - alpha) * p + alpha * hard_q

            # Compute cross-entropy loss
            eps = 1e-12
            neg_log_p = -torch.log(p.clamp_min(eps))
            per_sample_loss = (soft_q * neg_log_p).sum(dim=-1)
            active_losses = per_sample_loss[loss_mask]

            forward_time += time.time() - forward_start

            # ============================================================
            # Backward Pass with Weight Decay
            # ============================================================
            backward_start = time.time()
            optimizer.zero_grad()

            total_loss = torch.tensor(0.0, device=device)
            for idx, i in enumerate(active_indices):
                loss_i = active_losses[idx]
                if batch_target_inits[i] is not None:
                    target_norm = torch.norm(batch_target_inits[i])
                    delta_norm = torch.norm(batch_deltas[i])
                    wd = self.hparams.v_weight_decay * (delta_norm / (target_norm + 1e-8))
                    loss_i = loss_i + wd
                total_loss = total_loss + loss_i

            if total_loss.item() > 0:
                total_loss.backward()
                optimizer.step()

            # Constrain delta norms
            with torch.no_grad():
                for i in active_indices:
                    if batch_target_inits[i] is not None:
                        self._constrain_delta_norm_tensor(batch_deltas[i], batch_target_inits[i])

            backward_time += time.time() - backward_start

            # ============================================================
            # Validation Check
            # ============================================================
            if step > 0 and (step % 10 == 0 or step > self.hparams.v_num_grad_steps - 10):
                validation_start_time = time.time()
                validated_count = 0
                new_active_indices = []

                for idx, i in enumerate(active_indices):
                    if batch_target_inits[i] is None:
                        new_active_indices.append(i)
                        continue

                    predicted_token = torch.argmax(last[i]).item()
                    target_token = tgt_ids[i].item()
                    loss_value = active_losses[idx].item()

                    if predicted_token == target_token and loss_value < 0.05:
                        batch_satisfied[i] = True
                        final_z_vectors[i] = (batch_target_inits[i] + batch_deltas[i]).detach().clone()
                        validated_count += 1
                        continue

                    new_active_indices.append(i)

                active_indices = new_active_indices
                validation_time += time.time() - validation_start_time

        print(f"[TIMER] Training loop total: {time.time() - training_start:.4f}s")
        print(f"[TIMER]   - Forward passes: {forward_time:.4f}s")
        print(f"[TIMER]   - Backward passes: {backward_time:.4f}s")
        print(f"[TIMER]   - Validation: {validation_time:.4f}s")

        # ============================================================
        # Phase 6: Post-Processing and Cache Update
        # ============================================================
        for i in active_indices:
            if batch_target_inits[i] is not None:
                cur_z = batch_target_inits[i] + batch_deltas[i]
                ok, _p = self._test_z_vector_effectiveness(mt, targets[i], cur_z, target_layer)
                if ok:
                    batch_satisfied[i] = True
                    final_z_vectors[i] = cur_z.detach().clone()

        return final_z_vectors, [i for i, z in enumerate(final_z_vectors) if z is None]

    def _test_z_vector_effectiveness(
            self,
            mt: ModelAndTokenizer,
            edit_target: Dict,
            z_vector: torch.Tensor,
            layer: int
    ) -> Tuple[bool, float]:
        """
        Test z-vector effectiveness by temporarily applying it.

        Args:
            mt: Model and tokenizer
            edit_target: Edit target information
            z_vector: Current z-vector
            layer: Target layer number

        Returns:
            Tuple of (is_effective, target_probability)
        """
        model = mt.model
        tokenizer = mt.tokenizer
        query = edit_target["query"]
        target_docid = edit_target["target_docid"]
        position = edit_target["position"]
        full_target_docids = edit_target.get("full_target_docids", None)

        # Get target DocID token ID
        target_docid_token = f"${target_docid}$"
        target_token_id = tokenizer.convert_tokens_to_ids(target_docid_token)

        if target_token_id == tokenizer.unk_token_id:
            return False, 0.0

        # Prepare inputs
        encoder_inputs = tokenizer(
            query,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(model.device)

        decoder_input = self._build_decoder_input_with_context(
            mt, query, position, full_target_docids=full_target_docids
        )

        # Define temporary edit function
        def temp_edit_output_fn(cur_out, cur_layer):
            """Temporarily apply z-vector."""
            layer_name = f"decoder.block.{layer}.layer.2.DenseReluDense"

            if cur_layer == layer_name:
                if isinstance(cur_out, (list, tuple)):
                    tensor_out = cur_out[0]
                else:
                    tensor_out = cur_out

                # Apply z-vector at target position
                if len(tensor_out.shape) == 3:
                    tensor_out[:, -1, :] = z_vector
                elif len(tensor_out.shape) == 2:
                    tensor_out[-1, :] = z_vector

                # Update cur_out
                if isinstance(cur_out, (list, tuple)):
                    cur_out = list(cur_out)
                    cur_out[0] = tensor_out
                    cur_out = type(cur_out)(cur_out)
                else:
                    cur_out = tensor_out

            return cur_out

        # Apply temporary edit and compute probability
        with nethook.TraceDict(
                module=model,
                layers=[f"decoder.block.{layer}.layer.2.DenseReluDense"],
                retain_input=False,
                retain_output=True,
                edit_output=temp_edit_output_fn,
        ):
            with torch.no_grad():
                outputs = model(
                    input_ids=encoder_inputs["input_ids"],
                    attention_mask=encoder_inputs["attention_mask"],
                    decoder_input_ids=decoder_input,
                )

        # Compute target DocID probability
        logits = outputs.logits
        target_logits = logits[:, -1, :]
        probs = F.softmax(target_logits, dim=-1)
        target_prob = probs[0, target_token_id].item()

        # Check if target has highest probability among all DocIDs
        for i in range(128):
            if i != target_docid:
                prob = probs[0, mt.docid_token_ids[i]].item()
                if prob > target_prob:
                    return False, target_prob

        # Apply probability threshold if enabled
        if self.hparams.use_prob_threshold and target_prob > self.hparams.prob_threshold:
            return True, target_prob

        return False, target_prob

    def _constrain_delta_norm_tensor(self, delta_tensor: torch.Tensor, target_init: torch.Tensor):
        """
        Constrain delta tensor norm to maximum allowed value.

        Args:
            delta_tensor: Delta tensor to constrain (modified in-place)
            target_init: Initial target value (for reference)
        """
        if target_init is None:
            return

        with torch.no_grad():
            delta_norm = torch.norm(delta_tensor)
            max_norm = self.hparams.z_vector_max

            if delta_norm > max_norm:
                delta_tensor.mul_(max_norm / delta_norm)

    def _check_cache_for_same_docids(
            self,
            mt: ModelAndTokenizer,
            targets: List[Dict],
            target_layer: int,
            batch_satisfied: List[bool]
    ) -> Dict[int, torch.Tensor]:
        """
        Check cache for z-vectors with matching (layer, docid, position).

        Args:
            mt: Model and tokenizer
            targets: List of targets
            target_layer: Target layer index
            batch_satisfied: List tracking which targets are satisfied

        Returns:
            Dict mapping batch index to cached z-vector
        """
        hits = {}
        for i, t in enumerate(targets):
            if batch_satisfied[i]:
                continue

            # Cache key: (layer, docid, position)
            k = (target_layer, str(t["target_docid"]), t["position"])
            if k not in self.docid_z_cache:
                continue

            # Test each cached z-vector for this key
            for z in self.docid_z_cache[k]:
                flag, _prob = self._test_z_vector_effectiveness(mt, t, z, target_layer)
                if flag:
                    batch_satisfied[i] = True
                    hits[i] = z.to(mt.model.device, non_blocking=True)
                    break

        return hits

    # ============================================================
    # INPUT PREPARATION UTILITIES
    # ============================================================

    def _prepare_batch_encoder_inputs(self, mt: ModelAndTokenizer, targets: List[Dict]) -> Dict:
        """
        Prepare batch encoder inputs from targets.

        Args:
            mt: Model and tokenizer
            targets: List of edit targets

        Returns:
            Tokenized encoder inputs
        """
        queries = [target["query"] for target in targets]
        return mt.tokenizer(
            queries,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(mt.model.device)

    def _prepare_batch_decoder_inputs(
            self,
            mt: ModelAndTokenizer,
            targets: List[Dict],
            position: int
    ) -> torch.Tensor:
        """
        Prepare batch decoder inputs with consistent sequence lengths.

        All targets at the same position will have the same sequence length.

        Args:
            mt: Model and tokenizer
            targets: List of edit targets (same position)
            position: Current position

        Returns:
            Batch of decoder input tensors
        """
        batch_decoder_inputs = []

        for target in targets:
            decoder_tokens = [mt.model.config.decoder_start_token_id or mt.tokenizer.pad_token_id]

            # Add preceding docid context
            full_target_docids = target.get("full_target_docids", [])
            for j in range(position):
                if j < len(full_target_docids):
                    docid_token = f"${full_target_docids[j]}$"
                    docid_id = mt.tokenizer.convert_tokens_to_ids(docid_token)
                    if docid_id == mt.tokenizer.unk_token_id:
                        docid_id = mt.docid_token_ids[0]
                else:
                    docid_id = mt.docid_token_ids[0]
                decoder_tokens.append(docid_id)

            batch_decoder_inputs.append(torch.tensor(decoder_tokens, device=mt.model.device))

        # Same position means same length - stack directly
        return torch.stack(batch_decoder_inputs)

    def _get_batch_target_token_ids(self, mt: ModelAndTokenizer, targets: List[Dict]) -> torch.Tensor:
        """
        Get batch target token IDs.

        Args:
            mt: Model and tokenizer
            targets: List of edit targets

        Returns:
            Tensor of target token IDs
        """
        target_token_ids = []
        for target in targets:
            target_docid = target["target_docid"]
            target_docid_token = f"${target_docid}$"
            target_token_id = mt.tokenizer.convert_tokens_to_ids(target_docid_token)
            target_token_ids.append(target_token_id)
        return torch.tensor(target_token_ids, device=mt.model.device)

    def _build_decoder_past_prefix(
            self,
            model,
            encoder_outputs,
            attention_mask,
            decoder_input_ids,
    ):
        """
        Build decoder past key values for caching.

        Performs one forward pass without editing to get past_key_values,
        which can be reused for subsequent forward passes.

        Args:
            model: T5 model
            encoder_outputs: Encoder hidden states
            attention_mask: Attention mask
            decoder_input_ids: Decoder input IDs

        Returns:
            Past key values tuple
        """
        if decoder_input_ids.size(1) < 1:
            return None

        with torch.no_grad():
            out = model(
                encoder_outputs=encoder_outputs,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                use_cache=True,
                output_hidden_states=False,
                output_attentions=False,
            )

        return out.past_key_values

    def _build_decoder_input_with_context(
            self,
            mt: ModelAndTokenizer,
            query: str,
            position: int,
            edit_targets: Optional[List[Dict]] = None,
            full_target_docids: Optional[List[str]] = None,
    ) -> torch.Tensor:
        """
        Build decoder input sequence with correct preceding docid context.

        Uses teacher forcing with real preceding docids to ensure proper
        autoregressive context.

        Args:
            mt: Model and tokenizer
            query: Query text
            position: Current prediction position
            edit_targets: All edit targets (for finding same-query positions)
            full_target_docids: Complete target docid sequence

        Returns:
            Decoder input tensor
        """
        model = mt.model
        tokenizer = mt.tokenizer

        # Start decoder sequence
        decoder_start_token_id = model.config.decoder_start_token_id or tokenizer.pad_token_id
        decoder_input = torch.tensor([[decoder_start_token_id]], device=model.device)

        # Get real preceding docids
        real_docids = []

        # Strategy: Use provided full docid sequence
        if full_target_docids is not None:
            real_docids = full_target_docids
        else:
            raise ValueError("No full_target_docids provided for building decoder input")

        # Build token sequence for preceding positions
        for i in range(position):
            if i < len(real_docids):
                docid_token = f"${real_docids[i]}$"
                docid_id = tokenizer.convert_tokens_to_ids(docid_token)

                if docid_id == tokenizer.unk_token_id:
                    print(f"WARNING: DocID token {docid_token} not found, using $0$")
                    docid_id = mt.docid_token_ids[0]
            else:
                # Fallback to $0$ if not enough docids
                docid_id = mt.docid_token_ids[0]

            decoder_input = torch.cat([
                decoder_input,
                torch.tensor([[docid_id]], device=model.device)
            ], dim=1)

        return decoder_input

    # ============================================================
    # COVARIANCE COMPUTATION
    # ============================================================

    def _compute_covariance_data(
            self,
            mt: ModelAndTokenizer,
            layer_name: str,
            cov_data_file: str
    ) -> torch.Tensor:
        """
        Compute covariance matrix from DocID dataset.

        Key features:
        1. Load data from knowns format JSON file
        2. Compute covariance for each DocID output position
        3. Use teacher forcing to simulate generation
        4. Cache results to disk

        Args:
            mt: Model and tokenizer
            layer_name: Layer name for covariance computation
            cov_data_file: Path to knowns JSON file

        Returns:
            Covariance matrix tensor
        """
        model = mt.model
        tokenizer = mt.tokenizer

        # Generate cache key
        model_name = getattr(model.config, '_name_or_path', 'unknown_model')
        cache_key = self.covariance_manager._generate_cache_key(
            model_name=model_name,
            module_name=layer_name,
            cov_data_file=cov_data_file,
            sample_size=self.hparams.mom2_n_samples,
            dtype=self.hparams.mom2_dtype
        )

        print(f"Covariance cache key: {cache_key}")

        # Try loading from cache
        cached_matrix = self.covariance_manager.load_covariance(cache_key)
        if cached_matrix is not None:
            print(f"✓ Using cached covariance matrix for {layer_name}")
            print(f"✓ Cache hit! Shape: {cached_matrix.shape}")
            return cached_matrix.to(model.device)

        # Cache miss - compute covariance
        print(f"Cache miss. Computing DocID covariance from {cov_data_file} for layer {layer_name}")
        print(f"Target covariance shape should be [3072, 3072] for T5 FFN internal activations")

        # Check file existence
        if not os.path.exists(cov_data_file):
            raise FileNotFoundError(f"Covariance data file not found: {cov_data_file}")

        # Load knowns dataset
        try:
            knowns_dataset = KnownsDataset(cov_data_file)
            print(f"Loaded {len(knowns_dataset)} items from knowns dataset")
        except Exception as e:
            raise ValueError(f"Error loading knowns dataset: {e}")

        # Extract query->docid patterns
        docid_data = []
        docid_pattern = r'\$(\d+)\$'

        for item in knowns_dataset:
            try:
                query = item.get("prompt", "").strip()
                attribute = item.get("attribute", "").strip()

                if not query or not attribute:
                    continue

                # Extract DocID sequence from attribute
                docids = re.findall(docid_pattern, attribute)

                # Validate DocIDs are in valid range
                valid_docids = []
                for docid in docids:
                    if docid.isdigit() and int(docid) < mt.id_num:
                        valid_docids.append(docid)

                if valid_docids:
                    docid_data.append({
                        "query": query,
                        "docids": valid_docids,
                        "known_id": item.get("known_id", len(docid_data))
                    })

            except Exception as e:
                print(f"Error processing item: {e}")
                continue

        print(f"Extracted {len(docid_data)} valid query->docid mappings")

        if not docid_data:
            raise ValueError("No valid DocID data found in the dataset")

        # Compute covariance using optimized statistics
        stat = self.docid_layer_stats_optimized(
            model=model,
            tokenizer=tokenizer,
            layer_name=layer_name,
            docid_data=docid_data,
            mt=mt,
            sample_size=self.hparams.mom2_n_samples,
            precision=self.hparams.mom2_dtype,
        )

        covariance_matrix = stat.mom2.covariance().float().to("cpu")
        print(f"Final covariance matrix shape: {covariance_matrix.shape} (should be [3072, 3072])")

        # Save to cache
        metadata = {
            "model_name": model_name,
            "layer_name": layer_name,
            "data_file": cov_data_file,
            "sample_size": self.hparams.mom2_n_samples,
            "dtype": self.hparams.mom2_dtype,
            "num_docid_data": len(docid_data)
        }

        self.covariance_manager.save_covariance(covariance_matrix, cache_key, metadata)

        return covariance_matrix

    def docid_layer_stats_optimized(
            self,
            model,
            tokenizer,
            layer_name: str,
            docid_data: List[Dict],
            mt: ModelAndTokenizer,
            sample_size: Optional[int] = None,
            precision: Optional[str] = None,
    ) -> "CombinedStat":
        """
        Compute layer statistics for DocID generation using optimized sampling.

        This method uses teacher forcing to simulate autoregressive DocID generation
        and collects activation statistics from the target layer.

        Key optimizations:
        1. Batch processing for efficiency
        2. Smart sampling to ensure diversity
        3. Per-position statistics collection
        4. Memory-efficient activation collection

        Args:
            model: T5 model
            tokenizer: Tokenizer
            layer_name: Target layer name
            docid_data: List of query->docid mappings
            mt: Model and tokenizer wrapper
            sample_size: Number of samples to use (None = use all)
            precision: Precision for statistics (fp32/fp16)

        Returns:
            CombinedStat object containing mean and covariance
        """
        try:
            from .layer_stats import CombinedStat, Covariance
        except ImportError:  # run as a top-level script: python DOME.py
            from layer_stats import CombinedStat, Covariance

        print(f"\n{'=' * 60}")
        print(f"Computing layer statistics for: {layer_name}")
        print(f"{'=' * 60}")

        device = model.device
        dtype = torch.float32 if precision == "fp32" else torch.float16

        # Sample data if needed
        if sample_size is not None and sample_size < len(docid_data):
            sampled_indices = torch.randperm(len(docid_data))[:sample_size].tolist()
            sampled_data = [docid_data[i] for i in sampled_indices]
            print(f"Sampled {sample_size} from {len(docid_data)} total examples")
        else:
            sampled_data = docid_data
            print(f"Using all {len(sampled_data)} examples")

        # Initialize statistics collector
        combined_stat = CombinedStat(model.config.d_model)
        total_tokens_processed = 0

        # Process in batches
        batch_size = self.hparams.stats_batch_size
        num_batches = (len(sampled_data) + batch_size - 1) // batch_size

        print(f"Processing {num_batches} batches (batch_size={batch_size})")

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(sampled_data))
            batch_data = sampled_data[start_idx:end_idx]

            # Process this batch
            activations = self._collect_docid_activations_batch(
                model=model,
                tokenizer=tokenizer,
                layer_name=layer_name,
                batch_data=batch_data,
                mt=mt,
            )

            # Update statistics with collected activations
            for act in activations:
                act_tensor = act.to(dtype).to(device)
                combined_stat.add(act_tensor)
                total_tokens_processed += 1

            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed batch {batch_idx + 1}/{num_batches} "
                      f"({total_tokens_processed} tokens)")

        print(f"\n✓ Statistics computation complete")
        print(f"  Total tokens processed: {total_tokens_processed}")
        print(f"  Mean shape: {combined_stat.mean().shape}")
        print(f"  Covariance shape: {combined_stat.mom2.covariance().shape}")
        print(f"{'=' * 60}\n")

        return combined_stat

    def _collect_docid_activations_batch(
            self,
            model,
            tokenizer,
            layer_name: str,
            batch_data: List[Dict],
            mt: ModelAndTokenizer,
    ) -> List[torch.Tensor]:
        """
        Collect activations for a batch of DocID generation examples.

        Uses teacher forcing: feeds correct preceding DocIDs to model
        to collect intermediate activations at each position.

        Args:
            model: T5 model
            tokenizer: Tokenizer
            layer_name: Target layer name
            batch_data: Batch of query->docid mappings
            mt: Model and tokenizer wrapper

        Returns:
            List of activation tensors
        """
        all_activations = []

        for data_item in batch_data:
            query = data_item["query"]
            docids = data_item["docids"]

            # Encode query
            encoder_inputs = tokenizer(
                query,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(model.device)

            # Generate DocID sequence with teacher forcing
            # For each position, feed correct preceding DocIDs
            for pos in range(len(docids)):
                # Build decoder input up to current position
                decoder_tokens = [
                    model.config.decoder_start_token_id or tokenizer.pad_token_id
                ]

                # Add preceding DocIDs (teacher forcing)
                for j in range(pos):
                    docid_token = f"${docids[j]}$"
                    docid_id = tokenizer.convert_tokens_to_ids(docid_token)
                    if docid_id == tokenizer.unk_token_id:
                        docid_id = mt.docid_token_ids[0]
                    decoder_tokens.append(docid_id)

                decoder_input = torch.tensor(
                    [decoder_tokens],
                    device=model.device
                )

                # Collect activation from target layer
                with torch.no_grad():
                    with nethook.TraceDict(
                            module=model,
                            layers=[layer_name],
                            retain_input=False,
                            retain_output=True,
                    ) as traces:
                        _ = model(
                            input_ids=encoder_inputs["input_ids"],
                            attention_mask=encoder_inputs["attention_mask"],
                            decoder_input_ids=decoder_input,
                        )

                    # Extract activation from target layer
                    layer_output = traces[layer_name].output

                    if isinstance(layer_output, (tuple, list)):
                        activation = layer_output[0][:, -1, :].squeeze()
                    else:
                        activation = layer_output[:, -1, :].squeeze()

                    all_activations.append(activation.cpu())

        return all_activations

    # ============================================================
    # WEIGHT UPDATE COMPUTATION (DOME Algorithm Core)
    # ============================================================

    def _compute_weight_update(
            self,
            mt: ModelAndTokenizer,
            layer_idx: int,
            z_vectors: List[torch.Tensor],
            key_vectors: List[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute weight updates using DOME algorithm.

        The core DOME equation:
            W_new = W_old + λ * (Z - W_old @ K^T) @ K @ C^(-1)

        Where:
            - Z: Desired output representations (z-vectors)
            - K: Key vectors from intermediate layer
            - C: Covariance matrix of key vectors
            - λ: Update coefficient (mom2_update_weight)

        Args:
            mt: Model and tokenizer
            layer_idx: Target layer index
            z_vectors: List of desired output vectors
            key_vectors: List of corresponding key vectors

        Returns:
            Dictionary of weight updates for this layer
        """
        model = mt.model
        device = model.device

        # Get layer modules
        layer_name = f"decoder.block.{layer_idx}.layer.2.DenseReluDense"
        wi_name = f"{layer_name}.wi.weight"
        wo_name = f"{layer_name}.wo.weight"

        print(f"\n{'=' * 60}")
        print(f"Computing weight update for layer {layer_idx}")
        print(f"{'=' * 60}")

        # Stack vectors into matrices
        Z = torch.stack(z_vectors).to(device)  # [N, d_model]
        K = torch.stack(key_vectors).to(device)  # [N, d_model]

        print(f"Z matrix shape: {Z.shape}")
        print(f"K matrix shape: {K.shape}")

        # Load covariance matrix
        cov_data_file = self.hparams.covariance_data_file
        C = self._compute_covariance_data(mt, layer_name, cov_data_file)
        C = C.to(device)

        print(f"Covariance matrix shape: {C.shape}")

        # Add regularization to covariance matrix
        C_reg = C + self.hparams.mom2_eps * torch.eye(
            C.shape[0], device=device
        )

        # Compute C^(-1) using Cholesky decomposition for stability
        try:
            L = torch.linalg.cholesky(C_reg)
            C_inv = torch.cholesky_inverse(L)
        except RuntimeError:
            print("Warning: Cholesky decomposition failed, using pseudo-inverse")
            C_inv = torch.pinverse(C_reg)

        # Get current weights
        wi_weight = nethook.get_parameter(model, wi_name)
        wo_weight = nethook.get_parameter(model, wo_name)

        # Compute weight updates
        # For input projection: ΔW_i = λ * (Z - W_i @ K^T) @ K @ C^(-1)
        K_C_inv = K @ C_inv  # [N, d_model]

        residual = Z - (wi_weight @ K.T).T  # [N, d_model]
        delta_wi = self.hparams.mom2_update_weight * (
                residual.T @ K_C_inv
        )  # [d_model, d_model]

        # For output projection: similar computation
        delta_wo = self.hparams.mom2_update_weight * (
                (Z - (wo_weight @ K.T).T).T @ K_C_inv
        )  # [d_model, d_model]

        print(f"ΔW_i norm: {torch.norm(delta_wi).item():.6f}")
        print(f"ΔW_o norm: {torch.norm(delta_wo).item():.6f}")
        print(f"{'=' * 60}\n")

        return {
            wi_name: delta_wi,
            wo_name: delta_wo,
        }

    # ============================================================
    # MODEL EDITING AND APPLICATION
    # ============================================================

    def apply_dome_edit(
            self,
            mt: ModelAndTokenizer,
            edit_targets: List[Dict],
            keep_original_weights: bool = True,
    ) -> ModelAndTokenizer:
        """
        Apply DOME edits to model.

        High-level workflow:
        1. Group targets by position
        2. For each position:
           a. Compute z-vectors (desired outputs)
           b. Extract key vectors (intermediate activations)
           c. Compute weight updates using DOME algorithm
           d. Apply updates to model weights
        3. Validate edits

        Args:
            mt: Model and tokenizer to edit
            edit_targets: List of edit specifications
            keep_original_weights: Whether to save original weights

        Returns:
            Edited ModelAndTokenizer object
        """
        model = mt.model

        print(f"\n{'=' * 70}")
        print(f"Starting DOME Edit Process")
        print(f"{'=' * 70}")
        print(f"Total edit targets: {len(edit_targets)}")

        # Save original weights if requested
        if keep_original_weights:
            print("Saving original model weights...")
            self.original_weights = {}
            for name, param in model.named_parameters():
                if "DenseReluDense" in name:
                    self.original_weights[name] = param.data.clone()

        # Group targets by position for batch processing
        position_groups = self._group_targets_by_position(edit_targets)
        print(f"Grouped into {len(position_groups)} position groups")

        # Process each position group
        all_weight_updates = {}

        for position, targets in sorted(position_groups.items()):
            print(f"\n{'=' * 70}")
            print(f"Processing Position {position} ({len(targets)} targets)")
            print(f"{'=' * 70}")

            # Determine target layer for this position
            layer_idx = self._get_layer_for_position(position)
            print(f"Target layer: {layer_idx}")

            # Compute z-vectors for all targets at this position
            z_vectors, failed_indices = self._compute_z_vectors_batch(
                mt=mt,
                targets=targets,
                target_layer=layer_idx,
                position=position,
            )

            successful_count = len([z for z in z_vectors if z is not None])
            print(f"Successfully computed {successful_count}/{len(targets)} z-vectors")

            # Filter out failed targets
            valid_targets = []
            valid_z_vectors = []
            for i, z in enumerate(z_vectors):
                if z is not None:
                    valid_targets.append(targets[i])
                    valid_z_vectors.append(z)

            if not valid_z_vectors:
                print(f"Warning: No valid z-vectors for position {position}, skipping")
                continue

            # Extract key vectors for valid targets
            print(f"Extracting key vectors...")
            key_vectors = self._extract_key_vectors_batch(
                mt=mt,
                targets=valid_targets,
                layer_idx=layer_idx,
                position=position,
            )

            # Compute weight updates
            weight_updates = self._compute_weight_update(
                mt=mt,
                layer_idx=layer_idx,
                z_vectors=valid_z_vectors,
                key_vectors=key_vectors,
            )

            # Accumulate updates
            for param_name, delta in weight_updates.items():
                if param_name not in all_weight_updates:
                    all_weight_updates[param_name] = delta
                else:
                    all_weight_updates[param_name] += delta

        # Apply accumulated weight updates
        print(f"\n{'=' * 70}")
        print(f"Applying Weight Updates")
        print(f"{'=' * 70}")

        with torch.no_grad():
            for param_name, delta in all_weight_updates.items():
                current_param = nethook.get_parameter(model, param_name)
                current_param.add_(delta)
                print(f"✓ Updated {param_name}")

        print(f"\n{'=' * 70}")
        print(f"DOME Edit Complete")
        print(f"{'=' * 70}\n")

        return mt

    def _extract_key_vectors_batch(
            self,
            mt: ModelAndTokenizer,
            targets: List[Dict],
            layer_idx: int,
            position: int,
    ) -> List[torch.Tensor]:
        """
        Extract key vectors (intermediate activations) for targets.

        Key vectors are the inputs to the target layer, which will be used
        in the DOME weight update equation.

        Args:
            mt: Model and tokenizer
            targets: List of edit targets
            layer_idx: Target layer index
            position: Current position

        Returns:
            List of key vector tensors
        """
        model = mt.model
        tokenizer = mt.tokenizer
        layer_name = f"decoder.block.{layer_idx}.layer.2.DenseReluDense"

        key_vectors = []

        for target in targets:
            query = target["query"]
            full_target_docids = target.get("full_target_docids", [])

            # Prepare inputs
            encoder_inputs = tokenizer(
                query,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(model.device)

            decoder_input = self._build_decoder_input_with_context(
                mt=mt,
                query=query,
                position=position,
                full_target_docids=full_target_docids,
            )

            # Extract key vector (input to target layer)
            with torch.no_grad():
                with nethook.TraceDict(
                        module=model,
                        layers=[layer_name],
                        retain_input=True,
                        retain_output=False,
                ) as traces:
                    _ = model(
                        input_ids=encoder_inputs["input_ids"],
                        attention_mask=encoder_inputs["attention_mask"],
                        decoder_input_ids=decoder_input,
                    )

                # Get input to target layer
                layer_input = traces[layer_name].input

                if isinstance(layer_input, (tuple, list)):
                    key_vec = layer_input[0][:, -1, :].squeeze()
                else:
                    key_vec = layer_input[:, -1, :].squeeze()

                key_vectors.append(key_vec.cpu())

        return key_vectors

    def _get_layer_for_position(self, position: int) -> int:
        """
        Determine which layer to edit for a given DocID position.

        Strategy: Map positions to layers in a way that spreads edits
        across multiple layers to minimize interference.

        Args:
            position: DocID position (0-indexed)

        Returns:
            Layer index to edit
        """
        # Simple strategy: use later layers for later positions
        # T5-base has 12 decoder layers, use layers 6-11 for editing
        num_layers = 12
        editing_layers = list(range(6, num_layers))

        # Map position to layer cyclically
        layer_idx = editing_layers[position % len(editing_layers)]

        return layer_idx

    def restore_original_weights(self, mt: ModelAndTokenizer):
        """
        Restore model to original weights before editing.

        Args:
            mt: Model and tokenizer to restore
        """
        if not hasattr(self, 'original_weights'):
            print("Warning: No original weights saved")
            return

        print("Restoring original weights...")
        model = mt.model

        with torch.no_grad():
            for name, original_weight in self.original_weights.items():
                current_param = nethook.get_parameter(model, name)
                current_param.copy_(original_weight)

        print("✓ Weights restored")

    # ============================================================
    # EVALUATION AND VALIDATION
    # ============================================================

    def evaluate_edit_success(
            self,
            mt: ModelAndTokenizer,
            edit_targets: List[Dict],
    ) -> Dict[str, float]:
        """
        Evaluate success rate of applied edits.

        Args:
            mt: Edited model and tokenizer
            edit_targets: List of edit targets to validate

        Returns:
            Dictionary of evaluation metrics
        """
        model = mt.model
        tokenizer = mt.tokenizer

        total_targets = len(edit_targets)
        successful_edits = 0
        position_success = {}

        print(f"\n{'=' * 70}")
        print(f"Evaluating Edit Success")
        print(f"{'=' * 70}")

        for target in edit_targets:
            query = target["query"]
            target_docid = target["target_docid"]
            position = target["position"]
            full_target_docids = target.get("full_target_docids", [])

            # Build decoder input up to target position
            decoder_input = self._build_decoder_input_with_context(
                mt=mt,
                query=query,
                position=position,
                full_target_docids=full_target_docids,
            )

            # Encode query
            encoder_inputs = tokenizer(
                query,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(model.device)

            # Get model prediction
            with torch.no_grad():
                outputs = model(
                    input_ids=encoder_inputs["input_ids"],
                    attention_mask=encoder_inputs["attention_mask"],
                    decoder_input_ids=decoder_input,
                )

            logits = outputs.logits[:, -1, :]
            predicted_token_id = torch.argmax(logits, dim=-1).item()

            # Check if prediction matches target
            target_token = f"${target_docid}$"
            target_token_id = tokenizer.convert_tokens_to_ids(target_token)

            if predicted_token_id == target_token_id:
                successful_edits += 1
                position_success[position] = position_success.get(position, 0) + 1

        success_rate = successful_edits / total_targets if total_targets > 0 else 0

        print(f"\nOverall Success Rate: {success_rate:.2%}")
        print(f"Successful: {successful_edits}/{total_targets}")

        print(f"\nSuccess by Position:")
        for pos in sorted(position_success.keys()):
            pos_total = sum(1 for t in edit_targets if t["position"] == pos)
            pos_rate = position_success[pos] / pos_total if pos_total > 0 else 0
            print(f"  Position {pos}: {pos_rate:.2%} ({position_success[pos]}/{pos_total})")

        print(f"{'=' * 70}\n")

        return {
            "success_rate": success_rate,
            "successful_edits": successful_edits,
            "total_targets": total_targets,
            "position_success": position_success,
        }
