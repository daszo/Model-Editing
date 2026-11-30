"""MOSE: multiplicative orthogonal DocID editing.

Everything MOSE shares with DOME lives in `common`. This file holds only what
is unique to MOSE: seven methods that replace DOME's additive stage 3 with an
orthogonal Procrustes rotation, and the two lines that wire them into the
shared pipeline.

The two MOSE hyperparameters, `preserve_lambda` and `mose_svd_reg`, live on
`T5DocIDEditHyperParams` in `common` because the shared argument parser
constructs it.

Read this file top to bottom to read the contribution. Nothing here is DOME.
"""

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from util import nethook
from dsets import KnownsDataset

from util.editor import T5DocIDDOME
from util.model import ModelAndTokenizer
from util.pipeline import run


@dataclass
class MOSEPaperSpec:
    """Settings for MOSE as its paper and official code run it.

    Eq. 24 defaults are `../MOSE/hparams/MOSE/llama3-8b.yaml`: 25 steps at
    lr 0.1, weight decay 0.5, clamp 0.75 x ||h||. Layer selection (anchor plus
    one neighbour each side) is Section 5.2's text; the shipped yaml instead
    sets `auto_layer_selection: false` with five fixed layers, which is what
    `select_layers=False` + `fixed_layers` reproduces. Kept here rather than on the shared
    `T5DocIDEditHyperParams` because nothing outside MOSE reads them.

    Attributes:
        select_layers: Eq. 22 selection per position; False uses fixed_layers
        fixed_layers: Layers to edit when not selecting, in edit order
        candidate_layers: Layers Eq. 22 may pick from; None = all decoder blocks
        n_neighbours: Neighbours on each side of the anchor (paper: 1)
        n_probe: Edit targets per position used to score layers
        v_num_grad_steps, v_lr, v_weight_decay, clamp_norm_factor: Eq. 24
    """
    select_layers: bool = True
    fixed_layers: List[int] = field(default_factory=list)
    candidate_layers: Optional[List[int]] = None
    n_neighbours: int = 1
    n_probe: int = 64
    v_num_grad_steps: int = 25
    v_lr: float = 0.1
    v_weight_decay: float = 0.5
    clamp_norm_factor: float = 0.75


class T5DocIDMOSE(T5DocIDDOME):
    """DOME's editor with stage 3 replaced by a multiplicative orthogonal update.

    Stages 1 and 2 are inherited unchanged: group targets by DocID position,
    pick the layer per position, optimize z-vectors with the hybrid
    soft/hard-label strategy. Only the weight update differs.
    """
    # ============================================================
    # MOSE WEIGHT UPDATE (multiplicative orthogonal edit)
    # ============================================================

    def _mose_module_name(self, layer_idx: int) -> str:
        """Name of the linear map MOSE rotates: the FFN output projection.

        MOSE edits one genuine linear map, the one `decoder_module_tmp`
        already names (`...DenseReluDense.wo`). Its keys live in `d_ff` and
        its outputs live in `d_model`, which is the space the z-vectors from
        `_compute_z_vectors_batch` are optimized in. `wi` is not touched: a
        rotation is only defined for the map whose keys and values MOSE has.
        """
        return self.hparams.decoder_module_tmp.format(layer_idx)

    def _extract_mose_key_vectors_batch(
            self,
            mt: ModelAndTokenizer,
            targets: List[Dict],
            layer_idx: int,
            position: int,
    ) -> List[torch.Tensor]:
        """Extract MOSE keys: the inputs to `wo`, i.e. post-activation d_ff.

        Differs from `_extract_key_vectors_batch`, which traces the whole
        `DenseReluDense` block and so returns d_model vectors. Those are the
        block's input, not the keys of any single linear map. MOSE needs
        k such that `W0 @ k` is the quantity the z-vector replaces.

        Args:
            mt: Model and tokenizer
            targets: Edit targets sharing this position
            layer_idx: Decoder block being edited
            position: DocID position being edited

        Returns:
            One d_ff key tensor per target, on CPU.
        """
        model: Any = mt.model
        tokenizer: Any = mt.tokenizer
        module_name: str = self._mose_module_name(layer_idx)
        key_vectors: List[torch.Tensor] = []

        target: Dict
        for target in targets:
            query: str = target["query"]
            full_target_docids: List = target.get("full_target_docids", [])

            encoder_inputs: Any = tokenizer(
                query,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(model.device)

            decoder_input: torch.Tensor = self._build_decoder_input_with_context(
                mt=mt,
                query=query,
                position=position,
                full_target_docids=full_target_docids,
            )

            with torch.no_grad():
                traces: Any
                with nethook.TraceDict(
                        module=model,
                        layers=[module_name],
                        retain_input=True,
                        retain_output=False,
                ) as traces:
                    _out: Any = model(
                        input_ids=encoder_inputs["input_ids"],
                        attention_mask=encoder_inputs["attention_mask"],
                        decoder_input_ids=decoder_input,
                    )

                layer_input: Any = traces[module_name].input
                key_vec: torch.Tensor
                if isinstance(layer_input, (tuple, list)):
                    key_vec = layer_input[0][:, -1, :].squeeze()
                else:
                    key_vec = layer_input[:, -1, :].squeeze()

                key_vectors.append(key_vec.detach().float().cpu())

        return key_vectors

    def _load_mose_docid_data(self, cov_data_file: str, mt: ModelAndTokenizer) -> List[Dict]:
        """Parse a knowns-format file into query -> docID-sequence pairs.

        Same extraction `_compute_covariance_data` performs, kept separate so
        the MOSE path does not inherit that method's d_model accumulator.

        Args:
            cov_data_file: Path to the knowns JSON file (the preserved corpus)
            mt: Model and tokenizer, for the docID vocabulary bound

        Returns:
            List of {"query", "docids"} dicts.
        """
        if not os.path.exists(cov_data_file):
            raise FileNotFoundError(f"[MOSE] covariance data file not found: {cov_data_file}")

        knowns_dataset: Any = KnownsDataset(cov_data_file)
        docid_pattern: str = r'\$(\d+)\$'
        docid_data: List[Dict] = []

        item: Any
        for item in knowns_dataset:
            query: str = item.get("prompt", "").strip()
            attribute: str = item.get("attribute", "").strip()
            if not query or not attribute:
                continue

            docids: List[str] = re.findall(docid_pattern, attribute)
            valid_docids: List[str] = []
            docid: str
            for docid in docids:
                if docid.isdigit() and int(docid) < mt.id_num:
                    valid_docids.append(docid)

            if valid_docids:
                docid_data.append({"query": query, "docids": valid_docids})

        if not docid_data:
            raise ValueError(f"[MOSE] no valid docID data found in {cov_data_file}")

        print(f"[MOSE] parsed {len(docid_data)} query->docID pairs from {cov_data_file}")
        return docid_data

    def _collect_mose_preservation_keys(
            self,
            mt: ModelAndTokenizer,
            module_name: str,
            docid_data: List[Dict],
            sample_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Accumulate C = E[k kT] over the preserved corpus, in key space.

        Teacher-forces each preserved query's docID sequence and records the
        input to `module_name` at every docID position. The accumulator is
        sized to `d_ff` because that is the dimension of a `wo` key; the DOME
        path sizes its accumulator to `d_model`, which does not match the
        [3072, 3072] shape its own log line announces.

        Args:
            mt: Model and tokenizer
            module_name: Module whose input is the key (the `wo` projection)
            docid_data: Preserved query -> docID pairs
            sample_size: Cap on queries used; None uses all

        Returns:
            [d_ff, d_ff] uncentered second moment, on CPU in float32.
        """
        try:
            from .layer_stats import CombinedStat
        except ImportError:  # run as a top-level script: python MOSE.py
            from layer_stats import CombinedStat

        model: Any = mt.model
        tokenizer: Any = mt.tokenizer
        key_dim: int = model.config.d_ff

        sampled_data: List[Dict] = docid_data
        if sample_size is not None and sample_size < len(docid_data):
            sampled_indices: List[int] = torch.randperm(len(docid_data))[:sample_size].tolist()
            sampled_data = [docid_data[i] for i in sampled_indices]

        print(f"[MOSE] collecting preservation keys at {module_name} (dim {key_dim})")
        print(f"[MOSE] using {len(sampled_data)} preserved queries")

        stat: Any = CombinedStat(key_dim)
        total_keys: int = 0

        data_item: Dict
        for data_item in tqdm(sampled_data, desc="[MOSE] preservation keys"):
            query: str = data_item["query"]
            docids: List[str] = data_item["docids"]

            encoder_inputs: Any = tokenizer(
                query,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(model.device)

            pos: int
            for pos in range(len(docids)):
                decoder_tokens: List[int] = [
                    model.config.decoder_start_token_id or tokenizer.pad_token_id
                ]
                j: int
                for j in range(pos):
                    docid_token: str = f"${docids[j]}$"
                    docid_id: int = tokenizer.convert_tokens_to_ids(docid_token)
                    if docid_id == tokenizer.unk_token_id:
                        docid_id = mt.docid_token_ids[0]
                    decoder_tokens.append(docid_id)

                decoder_input: torch.Tensor = torch.tensor(
                    [decoder_tokens], device=model.device
                )

                with torch.no_grad():
                    traces: Any
                    with nethook.TraceDict(
                            module=model,
                            layers=[module_name],
                            retain_input=True,
                            retain_output=False,
                    ) as traces:
                        _out: Any = model(
                            input_ids=encoder_inputs["input_ids"],
                            attention_mask=encoder_inputs["attention_mask"],
                            decoder_input_ids=decoder_input,
                        )

                    layer_input: Any = traces[module_name].input
                    key_vec: torch.Tensor
                    if isinstance(layer_input, (tuple, list)):
                        key_vec = layer_input[0][:, -1, :].squeeze()
                    else:
                        key_vec = layer_input[:, -1, :].squeeze()

                    stat.add(key_vec.float())
                    total_keys += 1

        print(f"[MOSE] accumulated {total_keys} preservation keys")
        second_moment: torch.Tensor = stat.mom2.second_moment().float().cpu()
        print(f"[MOSE] C shape {tuple(second_moment.shape)}")
        return second_moment

    def _get_mose_covariance(
            self,
            mt: ModelAndTokenizer,
            layer_idx: int,
            cov_data_file: str,
    ) -> torch.Tensor:
        """Load or compute the key-space second moment for one layer.

        Cached through the existing `CovarianceManager`. DOME's fixed path now
        builds the same key for the `wo` module and stores the same statistic
        (normalized uncentered second moment of `wo` inputs at docID
        positions), so the two share cache files by design.

        The statistic describes whatever model is loaded when it is computed.
        Callers that edit must compute it for every layer they may touch
        BEFORE the first edit (see `precompute_mose_covariances`).
        """
        module_name: str = self._mose_module_name(layer_idx)

        if layer_idx in self.cov_cache:
            return self.cov_cache[layer_idx]

        model_name: str = getattr(mt.model.config, "_name_or_path", "unknown_model")
        cache_key: str = self.covariance_manager._generate_cache_key(
            model_name=model_name,
            module_name=module_name,
            cov_data_file=cov_data_file,
            sample_size=self.hparams.mom2_n_samples,
            dtype=self.hparams.mom2_dtype,
        )

        cached_matrix: Optional[torch.Tensor] = self.covariance_manager.load_covariance(cache_key)
        if cached_matrix is not None:
            print(f"[MOSE] covariance cache hit for {module_name}: {tuple(cached_matrix.shape)}")
            self.cov_cache[layer_idx] = cached_matrix
            return cached_matrix

        print(f"[MOSE] covariance cache miss for {module_name}, computing")
        docid_data: List[Dict] = self._load_mose_docid_data(cov_data_file, mt)
        second_moment: torch.Tensor = self._collect_mose_preservation_keys(
            mt=mt,
            module_name=module_name,
            docid_data=docid_data,
            sample_size=self.hparams.mom2_n_samples,
        )

        metadata: Dict = {
            "model_name": model_name,
            "module_name": module_name,
            "data_file": cov_data_file,
            "sample_size": self.hparams.mom2_n_samples,
            "dtype": self.hparams.mom2_dtype,
            "space": "wo_input_d_ff",
            "statistic": "uncentered_second_moment",
        }
        self.covariance_manager.save_covariance(second_moment, cache_key, metadata)
        self.cov_cache[layer_idx] = second_moment
        return second_moment

    def _compute_mose_rotation(
            self,
            mt: ModelAndTokenizer,
            layer_idx: int,
            z_vectors: List[torch.Tensor],
            key_vectors: List[torch.Tensor],
            cov: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Solve MOSE's orthogonal Procrustes problem for one layer.

        The update is multiplicative, not additive. With W0 the current
        projection, K_E the edit keys, V_E the target values and C the
        preserved-key second moment:

            M = lam * (W0 C W0^T) + V_E K_E^T W0^T
            R = U V^T,   where  M = U S V^T
            W_new = R W0

        R is the orthogonal matrix maximizing tr(R^T M), i.e. the nearest
        orthogonal matrix to M. Written as a stacked alignment the two terms
        are the two column blocks of a single Procrustes problem:

            A = [sqrt(lam) W0 K0 | W0 K_E],  B = [sqrt(lam) W0 K0 | V_E]

        since B A^T = lam W0 (K0 K0^T) W0^T + V_E K_E^T W0^T, and
        C = K0 K0^T / n with the count folded into lam. The preserved block
        pins R to the identity in directions the model actually uses; the edit
        block turns it where the new docIDs need it.

        Because R is orthogonal, no singular value of W is amplified, which is
        the property that is supposed to hold up over a stream of rounds where
        an additive delta accumulates without bound.

        Args:
            mt: Model and tokenizer
            layer_idx: Decoder block being edited
            z_vectors: Desired outputs, d_model each
            key_vectors: Edit keys, d_ff each
            cov: [d_ff, d_ff] preserved-key second moment

        Returns:
            {weight_name: W_new} holding the full new weight, not a delta.
        """
        model: Any = mt.model
        module_name: str = self._mose_module_name(layer_idx)
        weight_name: str = f"{module_name}.weight"

        W_param: torch.Tensor = nethook.get_parameter(model, weight_name)
        device: Any = W_param.device
        W0: torch.Tensor = W_param.detach().to(device=device, dtype=torch.float32)

        K_E: torch.Tensor = torch.stack(
            [k.flatten() for k in key_vectors], dim=1
        ).to(device=device, dtype=torch.float32)
        V_E: torch.Tensor = torch.stack(
            [z.flatten() for z in z_vectors], dim=1
        ).to(device=device, dtype=torch.float32)
        C: torch.Tensor = cov.to(device=device, dtype=torch.float32)

        print(f"\n{'=' * 60}")
        print(f"[MOSE] rotating {weight_name}")
        print(f"{'=' * 60}")
        print(f"[MOSE] W0 {tuple(W0.shape)}  K_E {tuple(K_E.shape)}  V_E {tuple(V_E.shape)}  C {tuple(C.shape)}")

        if W0.shape[1] != K_E.shape[0]:
            raise RuntimeError(
                f"[MOSE] key dim {K_E.shape[0]} does not match {weight_name} "
                f"input dim {W0.shape[1]}; keys must be inputs to this projection"
            )
        if W0.shape[0] != V_E.shape[0]:
            raise RuntimeError(
                f"[MOSE] z dim {V_E.shape[0]} does not match {weight_name} "
                f"output dim {W0.shape[0]}"
            )
        if C.shape[0] != W0.shape[1] or C.shape[1] != W0.shape[1]:
            raise RuntimeError(
                f"[MOSE] covariance {tuple(C.shape)} is not in key space "
                f"[{W0.shape[1]}, {W0.shape[1]}]"
            )

        lam: float = float(self.hparams.preserve_lambda) * float(self.hparams.mom2_update_weight)
        preserve_term: torch.Tensor = lam * (W0 @ C @ W0.T)
        edit_term: torch.Tensor = V_E @ K_E.T @ W0.T
        M: torch.Tensor = preserve_term + edit_term

        print(f"[MOSE] lam {lam:.4g}  ||preserve|| {torch.linalg.matrix_norm(preserve_term).item():.4g}"
              f"  ||edit|| {torch.linalg.matrix_norm(edit_term).item():.4g}")

        if self.hparams.mose_svd_reg > 0:
            M = M + self.hparams.mose_svd_reg * torch.eye(
                M.shape[0], device=device, dtype=M.dtype
            )

        U: torch.Tensor
        S: torch.Tensor
        Vh: torch.Tensor
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        R: torch.Tensor = U @ Vh
        W_new: torch.Tensor = R @ W0

        eye: torch.Tensor = torch.eye(R.shape[0], device=device, dtype=R.dtype)
        before: float = torch.linalg.matrix_norm(W0 @ K_E - V_E).item()
        after: float = torch.linalg.matrix_norm(W_new @ K_E - V_E).item()
        print(f"[MOSE] ||R - I|| {torch.linalg.matrix_norm(R - eye).item():.6f}"
              f"  orthogonality err {torch.linalg.matrix_norm(R.T @ R - eye).item():.2e}"
              f"  det sign {torch.sign(torch.linalg.det(R)).item():+.0f}")
        print(f"[MOSE] edit residual {before:.4f} -> {after:.4f}")
        print(f"[MOSE] smallest singular value of M {S[-1].item():.4g}")
        print(f"{'=' * 60}\n")

        return {weight_name: W_new.to(W_param.dtype)}

    def apply_mose_edit(
            self,
            mt: ModelAndTokenizer,
            edit_targets: List[Dict],
            cov_data_file: str,
            keep_original_weights: bool = True,
    ) -> ModelAndTokenizer:
        """Apply MOSE edits to the model.

        Stages 1 and 2 are DOME's, unchanged: group targets by docID position,
        pick the layer per position, optimize z-vectors with the hybrid
        soft/hard-label strategy. Stage 3 is replaced by the multiplicative
        orthogonal update.

        Each position group is written into the model as soon as its rotation
        is solved, rather than accumulated and applied at the end the way
        `apply_dome_edit` does. Rotations compose multiplicatively, so summing
        them would leave the product non-orthogonal and throw away the
        property the method exists for. Writing in sequence also means a later
        group that lands on the same layer solves against the already-rotated
        W0, which is how MOSE is specified for sequential edits.

        `cov_data_file` is an explicit argument rather than a hyperparameter
        because `T5DocIDEditHyperParams` has no `covariance_data_file` field;
        for the streaming diagnostic it stays pinned to the initial corpus.

        Args:
            mt: Model and tokenizer to edit
            edit_targets: Edit specifications
            cov_data_file: Knowns file defining the preserved corpus
            keep_original_weights: Save pre-edit FFN weights for restore

        Returns:
            The edited ModelAndTokenizer.
        """
        model: Any = mt.model

        print(f"\n{'=' * 70}")
        print(f"[MOSE] starting edit process")
        print(f"{'=' * 70}")
        print(f"[MOSE] total edit targets: {len(edit_targets)}")
        print(f"[MOSE] preserve_lambda {self.hparams.preserve_lambda} "
              f"mom2_update_weight {self.hparams.mom2_update_weight} "
              f"svd_reg {self.hparams.mose_svd_reg}")

        if keep_original_weights:
            print("[MOSE] saving original model weights")
            self.original_weights = {}
            name: str
            param: torch.Tensor
            for name, param in model.named_parameters():
                if "DenseReluDense" in name:
                    self.original_weights[name] = param.data.clone()

        position_groups: Dict[int, List[Dict]] = self._group_targets_by_position(edit_targets)
        print(f"[MOSE] grouped into {len(position_groups)} position groups")

        rotated_layers: List[int] = []

        position: int
        targets: List[Dict]
        for position, targets in sorted(position_groups.items()):
            print(f"\n{'=' * 70}")
            print(f"[MOSE] position {position} ({len(targets)} targets)")
            print(f"{'=' * 70}")

            layer_idx: int = self._get_layer_for_position(position)
            print(f"[MOSE] target layer: {layer_idx}")

            z_vectors: List[Optional[torch.Tensor]]
            failed_indices: List[int]
            z_vectors, failed_indices = self._compute_z_vectors_batch(
                mt=mt,
                targets=targets,
                target_layer=layer_idx,
                position=position,
            )

            valid_targets: List[Dict] = []
            valid_z_vectors: List[torch.Tensor] = []
            i: int
            z: Optional[torch.Tensor]
            for i, z in enumerate(z_vectors):
                if z is not None:
                    valid_targets.append(targets[i])
                    valid_z_vectors.append(z)

            print(f"[MOSE] {len(valid_z_vectors)}/{len(targets)} z-vectors computed")

            if not valid_z_vectors:
                print(f"[MOSE] no valid z-vectors for position {position}, skipping")
                continue

            print(f"[MOSE] extracting key vectors")
            key_vectors: List[torch.Tensor] = self._extract_mose_key_vectors_batch(
                mt=mt,
                targets=valid_targets,
                layer_idx=layer_idx,
                position=position,
            )

            cov: torch.Tensor = self._get_mose_covariance(
                mt=mt,
                layer_idx=layer_idx,
                cov_data_file=cov_data_file,
            )

            new_weights: Dict[str, torch.Tensor] = self._compute_mose_rotation(
                mt=mt,
                layer_idx=layer_idx,
                z_vectors=valid_z_vectors,
                key_vectors=key_vectors,
                cov=cov,
            )

            with torch.no_grad():
                param_name: str
                new_weight: torch.Tensor
                for param_name, new_weight in new_weights.items():
                    current_param: torch.Tensor = nethook.get_parameter(model, param_name)
                    current_param.copy_(new_weight.to(current_param.device))
                    print(f"[MOSE] wrote {param_name}")

            rotated_layers.append(layer_idx)

        print(f"\n{'=' * 70}")
        print(f"[MOSE] edit complete, rotated layers {rotated_layers}")
        print(f"{'=' * 70}\n")

        return mt

    # ============================================================
    # MOSE AS SPECIFIED: RESIDUAL GENERATION AND LAYER SELECTION
    # ============================================================
    #
    # Everything above takes DOME's z-vectors (stage 2) and puts each docID
    # position on one fixed layer. The MOSE paper and its official code do
    # neither. They:
    #
    #   * optimize the target in the RESIDUAL STREAM at the output of the last
    #     edited block, with 25 Adam steps at lr 0.1, weight decay
    #     0.5 * ||delta|| / ||h||^2 and a clamp ||delta|| <= 0.75 * ||h||
    #     (Appendix A, Eq. 24; `compute_z` with the llama3-8b.yaml values);
    #   * pick an anchor layer per batch of edits by Eq. 22 and edit the anchor
    #     plus its two neighbours (Section 5.2);
    #   * spread the residual over those layers, layer i of L taking
    #     (z - h_now) / (L - i), re-measured after each earlier layer is
    #     written (`mose_main.py:144`).
    #
    # The methods below implement exactly that on top of the existing
    # rotation solver, so stage 3 (`_compute_mose_rotation`) is unchanged.

    def _mose_block_name(self, layer_idx: int) -> str:
        """The decoder block whose output is the residual stream at layer_idx."""
        return f"decoder.block.{layer_idx}"

    def _trace_mose_batch(
            self,
            mt: ModelAndTokenizer,
            targets: List[Dict],
            position: int,
            key_layer: int,
            hidden_layer: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Keys at `key_layer` and residual stream at `hidden_layer`, batched.

        One forward per chunk of `z_batch_size` targets, chunked in order of
        query length as `_compute_z_vectors_batch` does. Same values as
        `_extract_mose_key_vectors_batch`, which runs one forward per target;
        at 36,000 targets per round and three layers per position that loop
        dominates the edit time.

        Returns:
            (K [d_ff, n], H [d_model, n]) in float32 on the model device, in
            the caller's order.
        """
        model: Any = mt.model
        wo_name: str = self._mose_module_name(key_layer)
        block_name: str = self._mose_block_name(hidden_layer)
        n: int = len(targets)
        K: torch.Tensor = torch.zeros(model.config.d_ff, n, device=model.device)
        H: torch.Tensor = torch.zeros(model.config.d_model, n, device=model.device)
        chunk: int = max(1, int(self.hparams.z_batch_size))
        order: List[int] = sorted(range(n), key=lambda i: len(targets[i]["query"]))

        start: int
        for start in range(0, n, chunk):
            idx: List[int] = order[start:start + chunk]
            sub: List[Dict] = [targets[i] for i in idx]
            enc: Any = self._prepare_batch_encoder_inputs(mt, sub)
            dec: torch.Tensor = self._prepare_batch_decoder_inputs(mt, sub, position)
            traces: Any
            with torch.no_grad(), nethook.TraceDict(
                    module=model, layers=[wo_name, block_name],
                    retain_input=True, retain_output=True,
            ) as traces:
                _out: Any = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                  decoder_input_ids=dec, use_cache=False)
            k_in: Any = traces[wo_name].input
            k_in = k_in[0] if isinstance(k_in, (tuple, list)) else k_in
            h_out: Any = traces[block_name].output
            h_out = h_out[0] if isinstance(h_out, (tuple, list)) else h_out
            pos_idx: torch.Tensor = torch.tensor(idx, device=model.device)
            K[:, pos_idx] = k_in[:, -1, :].float().T
            H[:, pos_idx] = h_out[:, -1, :].float().T
        return K, H

    def _compute_mose_residual_targets(
            self,
            mt: ModelAndTokenizer,
            targets: List[Dict],
            position: int,
            z_layer: int,
            spec: "MOSEPaperSpec",
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """MOSE's target generation (Eq. 24, `compute_z`) for one position.

        For each target, optimize delta added to the residual stream at the
        output of block `z_layer`, at the last decoder token, so the model
        predicts the target docID token at this position:

            loss = -log p(target) + wd * ||delta|| / ||h||^2
            after each step: ||delta|| <= clamp * ||h||

        Each row stops on its own, as `compute_z` does per request: once its
        loss (NLL + weight decay) is below 5e-2, or at the last step, its delta
        is frozen and no further update reaches it. As in `compute_z` the last
        step only measures, so at most v_num_grad_steps - 1 updates are made.
        With rows frozen individually, chunking does not change any z.

        Deviations, stated: (a) Eq. 24's KL term keeps "{subject} is a"
        prompts stable; a docID prefix has no such prompt, so it is dropped
        (kl_factor = 0). (b) Eq. 23-24 average over N random context prefixes
        x_j; here each target is one query (DOME already supplies several
        pseudo-queries per doc), so N = 1.

        Returns:
            (Z [d_model, n] targets, H [d_model, n] residual before the edit,
             summary stats) on the model device.
        """
        model: Any = mt.model
        device: Any = model.device
        block_name: str = self._mose_block_name(z_layer)
        n: int = len(targets)
        Z: torch.Tensor = torch.zeros(model.config.d_model, n, device=device)
        H: torch.Tensor = torch.zeros(model.config.d_model, n, device=device)
        final_p: torch.Tensor = torch.zeros(n, device=device)
        chunk: int = max(1, int(self.hparams.z_batch_size))
        order: List[int] = sorted(range(n), key=lambda i: len(targets[i]["query"]))

        from transformers.modeling_outputs import BaseModelOutput

        start: int
        for start in range(0, n, chunk):
            idx: List[int] = order[start:start + chunk]
            sub: List[Dict] = [targets[i] for i in idx]
            b: int = len(sub)
            enc: Any = self._prepare_batch_encoder_inputs(mt, sub)
            dec: torch.Tensor = self._prepare_batch_decoder_inputs(mt, sub, position)
            tgt: torch.Tensor = self._get_batch_target_token_ids(mt, sub)
            with torch.no_grad():
                enc_states: torch.Tensor = model.encoder(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state

            delta: torch.Tensor = torch.zeros(b, model.config.d_model, device=device, requires_grad=True)
            opt: torch.optim.Optimizer = torch.optim.Adam([delta], lr=spec.v_lr)
            h_init: List[Optional[torch.Tensor]] = [None]

            def add_delta(cur_out: Any, cur_layer: str) -> Any:
                if cur_layer != block_name:
                    return cur_out
                hidden: torch.Tensor = cur_out[0] if isinstance(cur_out, (tuple, list)) else cur_out
                if h_init[0] is None:
                    h_init[0] = hidden[:, -1, :].detach().clone()
                new_hidden: torch.Tensor = hidden.clone()
                new_hidden[:, -1, :] = h_init[0] + delta
                if isinstance(cur_out, (tuple, list)):
                    return type(cur_out)([new_hidden] + list(cur_out[1:]))
                return new_hidden

            done: torch.Tensor = torch.zeros(b, dtype=torch.bool, device=device)
            p_done: torch.Tensor = torch.zeros(b, device=device)
            step: int
            for step in range(spec.v_num_grad_steps):
                with nethook.TraceDict(module=model, layers=[block_name], edit_output=add_delta):
                    logits: torch.Tensor = model(
                        encoder_outputs=BaseModelOutput(last_hidden_state=enc_states),
                        attention_mask=enc["attention_mask"], decoder_input_ids=dec, use_cache=False,
                    ).logits[:, -1, :]
                nll: torch.Tensor = -F.log_softmax(logits.float(), dim=-1).gather(1, tgt.view(-1, 1)).squeeze(1)
                h_norm: torch.Tensor = h_init[0].float().norm(dim=1)
                wd: torch.Tensor = spec.v_weight_decay * delta.norm(dim=1) / h_norm ** 2
                loss_row: torch.Tensor = nll + wd
                newly: torch.Tensor = ~done & ((loss_row < 5e-2) | (step == spec.v_num_grad_steps - 1))
                p_done[newly] = torch.exp(-nll.detach()[newly])
                done = done | newly
                if bool(done.all()):
                    break
                frozen: torch.Tensor = delta.detach().clone()
                opt.zero_grad()
                loss_row[~done].sum().backward()
                opt.step()
                with torch.no_grad():
                    delta[done] = frozen[done]
                    max_norm: torch.Tensor = spec.clamp_norm_factor * h_norm
                    d_norm: torch.Tensor = delta.norm(dim=1)
                    scale: torch.Tensor = torch.where(d_norm > max_norm, max_norm / d_norm.clamp_min(1e-12),
                                                      torch.ones_like(d_norm))
                    delta.mul_(scale.unsqueeze(1))

            pos_idx: torch.Tensor = torch.tensor(idx, device=device)
            Z[:, pos_idx] = (h_init[0].float() + delta.detach()).T
            H[:, pos_idx] = h_init[0].float().T
            final_p[pos_idx] = p_done

        ratio: torch.Tensor = (Z - H).norm(dim=0) / H.norm(dim=0).clamp_min(1e-12)
        stats: Dict[str, float] = {
            "z_layer": float(z_layer),
            "mean_delta_over_h": ratio.mean().item(),
            "mean_p_target_at_z": final_p.mean().item(),
            "frac_p_target_over_half": (final_p > 0.5).float().mean().item(),
        }
        return Z, H, stats

    def _select_mose_layers(
            self,
            mt: ModelAndTokenizer,
            targets: List[Dict],
            position: int,
            spec: "MOSEPaperSpec",
    ) -> Tuple[List[int], Dict[str, float]]:
        """MOSE layer selection (Section 5.2, Eq. 22) for one position group.

            l* = argmin_l || (V_E^l - W0^l K_E^l) / (||W0^l||_2 * sigma(x W_fc^l)) ||_F

        then edit {l* - 1, l*, l* + 1}. Two readings are forced, both stated:

          * V_E^l carries a layer superscript, so the target is generated at
            each candidate layer. V - W0 K at the `wo` output of block l is then
            z^l - h^l, because `wo`'s output is added straight into the residual
            stream of that block. (The official `_select_layers` instead reuses
            one target from the last candidate layer for every candidate.)
          * The numerator is d_model x n, sigma(x W_fc) = the `wo` key is
            d_ff x n, so the elementwise division in Eq. 22 is undefined. Eq. 21
            measures activation strength as ||sigma(x W_fc)||_2, so each column
            is divided by ||W0||_2 * ||k_j||_2. (The official code multiplies
            elementwise, which only runs when d_model == d_ff.)

        Scored on an evenly spaced probe of `n_probe` targets from the group,
        which are edit targets only; no test query is involved.
        """
        model: Any = mt.model
        candidates: List[int] = spec.candidate_layers or list(range(model.config.num_decoder_layers))
        step: int = max(1, len(targets) // max(1, spec.n_probe))
        probe: List[Dict] = targets[::step][:spec.n_probe]
        scores: Dict[str, float] = {}

        layer: int
        for layer in candidates:
            Z: torch.Tensor
            H: torch.Tensor
            _st: Dict[str, float]
            Z, H, _st = self._compute_mose_residual_targets(mt, probe, position, layer, spec)
            K: torch.Tensor
            _h: torch.Tensor
            K, _h = self._trace_mose_batch(mt, probe, position, key_layer=layer, hidden_layer=layer)
            W0: torch.Tensor = nethook.get_parameter(
                model, f"{self._mose_module_name(layer)}.weight").detach().float()
            spec_norm: torch.Tensor = torch.linalg.matrix_norm(W0, ord=2)
            denom: torch.Tensor = spec_norm * K.norm(dim=0).clamp_min(1e-12)
            scores[str(layer)] = torch.linalg.matrix_norm((Z - H) / denom.unsqueeze(0)).item()

        anchor: int = int(min(scores, key=lambda k: scores[k]))
        chosen: List[int] = [l for l in range(anchor - spec.n_neighbours, anchor + spec.n_neighbours + 1)
                             if l in candidates]
        print(f"[MOSE-paper] position {position}: Eq. 22 scores "
              + " ".join(f"{k}:{v:.4g}" for k, v in scores.items())
              + f" -> anchor {anchor}, layers {chosen}")
        return chosen, scores

    def precompute_mose_covariances(
            self,
            mt: ModelAndTokenizer,
            layers: List[int],
            cov_data_file: str,
    ) -> None:
        """Compute C for every layer an edit may touch, on the current model.

        K0 is the preserved corpus as the UNEDITED model represents it
        (Section 5.1). `_get_mose_covariance` computes C lazily from whatever
        model is loaded and caches it for good, so a layer first reached
        mid-edit would get C from a partly rotated model. Call this once,
        before any edit, with every candidate and fixed layer.
        """
        layer: int
        for layer in sorted(set(layers)):
            self._get_mose_covariance(mt=mt, layer_idx=layer, cov_data_file=cov_data_file)

    def apply_mose_paper_edit(
            self,
            mt: ModelAndTokenizer,
            edit_targets: List[Dict],
            cov_data_file: str,
            spec: "MOSEPaperSpec",
    ) -> List[Dict[str, Any]]:
        """MOSE as its paper specifies it, for one batch of edits.

        Per docID position (positions are separate prediction steps, so each
        is its own batch of edits, as DOME groups them):

          1. layers = Eq. 22 selection, or `spec.fixed_layers`;
          2. Z = residual-stream targets at the last of those layers (Eq. 24);
          3. for layer i of L, in order: re-measure keys K and the current
             residual H at the last layer, set V = W0 K + (Z - H) / (L - i),
             solve the rotation with the unchanged `_compute_mose_rotation`,
             write it, so the next layer sees the rotated model.

        Batch-sequential editing (several batches, one after another) is the
        caller's loop: call this once per batch on the already edited model.

        Returns:
            One info dict per position: layers, Eq. 22 scores, target stats,
            residual norms before and after each layer's rotation.
        """
        model: Any = mt.model
        info: List[Dict[str, Any]] = []
        groups: Dict[int, List[Dict]] = self._group_targets_by_position(edit_targets)

        position: int
        targets: List[Dict]
        for position, targets in sorted(groups.items()):
            layers: List[int]
            scores: Dict[str, float] = {}
            if spec.select_layers:
                layers, scores = self._select_mose_layers(mt, targets, position, spec)
            else:
                layers = list(spec.fixed_layers)
            z_layer: int = layers[-1]
            Z: torch.Tensor
            _H0: torch.Tensor
            z_stats: Dict[str, float]
            Z, _H0, z_stats = self._compute_mose_residual_targets(mt, targets, position, z_layer, spec)
            entry: Dict[str, Any] = {"position": position, "n_targets": len(targets), "layers": layers,
                                     "eq22_scores": scores, "z": z_stats, "per_layer": []}

            i: int
            layer: int
            for i, layer in enumerate(layers):
                K: torch.Tensor
                H: torch.Tensor
                K, H = self._trace_mose_batch(mt, targets, position, key_layer=layer, hidden_layer=z_layer)
                wname: str = f"{self._mose_module_name(layer)}.weight"
                param: torch.Tensor = nethook.get_parameter(model, wname)
                W0: torch.Tensor = param.detach().float().clone()
                resid: torch.Tensor = (Z - H) / (len(layers) - i)
                V: torch.Tensor = W0 @ K + resid
                # Rotation keeps ||W k|| fixed, so a target W k + resid is only reachable
                # by R if ||W k + resid|| = ||W k||. Ratio far from 1 = unreachable for that key.
                len_ratio: torch.Tensor = V.norm(dim=0) / (W0 @ K).norm(dim=0).clamp_min(1e-12)
                cov: torch.Tensor = self._get_mose_covariance(mt=mt, layer_idx=layer, cov_data_file=cov_data_file)
                new_w: Dict[str, torch.Tensor] = self._compute_mose_rotation(
                    mt=mt, layer_idx=layer, z_vectors=list(V.T), key_vectors=list(K.T), cov=cov)
                W1: torch.Tensor = new_w[wname].float()
                with torch.no_grad():
                    param.copy_(new_w[wname].to(device=param.device, dtype=param.dtype))
                entry["per_layer"].append({
                    "layer": layer,
                    "share": 1.0 / (len(layers) - i),
                    "len_ratio_mean": len_ratio.mean().item(),
                    "len_ratio_p90": len_ratio.quantile(0.9).item(),
                    "len_ratio_max": len_ratio.max().item(),
                    "frac_len_off_5pct": ((len_ratio - 1).abs() > 0.05).float().mean().item(),
                    "residual_before": torch.linalg.matrix_norm(resid).item(),
                    "residual_after": torch.linalg.matrix_norm(V - W1 @ K).item(),
                    "rel_weight_change": (torch.linalg.matrix_norm(W1 - W0)
                                          / torch.linalg.matrix_norm(W0)).item(),
                })

            _K: torch.Tensor
            H_end: torch.Tensor
            _K, H_end = self._trace_mose_batch(mt, targets, position, key_layer=z_layer, hidden_layer=z_layer)
            entry["z_gap_before"] = (Z - _H0).norm(dim=0).mean().item()
            entry["z_gap_after"] = (Z - H_end).norm(dim=0).mean().item()
            print(f"[MOSE-paper] position {position}: layers {layers}, mean ||z - h|| "
                  f"{entry['z_gap_before']:.4g} -> {entry['z_gap_after']:.4g}")
            info.append(entry)
        return info


# ============================================================
# ENTRY POINT
# ============================================================

def apply_mose(
        editor: T5DocIDMOSE,
        mt: ModelAndTokenizer,
        requests: List[Dict],
        args: Any,
) -> ModelAndTokenizer:
    """Stage 7 for MOSE: rotate each edited layer instead of adding a delta.

    `cov_data_file` is passed through because the preserved-key second moment
    is defined by the initial corpus, not by the edit batch.
    """
    return editor.apply_mose_edit(
        mt=mt,
        edit_targets=requests,
        cov_data_file=args.cov_data_file,
    )


if __name__ == "__main__":
    run(
        editor_cls=T5DocIDMOSE,
        apply_edit=apply_mose,
        banner="T5-MOSE: Orthogonal DocID Editing for Generative Retrieval",
        done_banner="MOSE EDITING COMPLETE",
    )
