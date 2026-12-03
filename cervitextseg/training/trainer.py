"""The single nnU-Net trainer exposed by the CerviTextSeg package."""

import os
import json
from typing import Union, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.amp import autocast, GradScaler

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

from cervitextseg.training.loss import build_voxtell_loss

CERVITEXTSEG_TEXT_ENCODING_MODEL = "Qwen3-Embedding-4B"
CERVITEXTSEG_NUM_PROMPTS = 1
CERVITEXTSEG_PRETRAINED_EMBEDDINGS = None
CERVITEXTSEG_PRETRAINED_WEIGHTS = None
CERVITEXTSEG_NETWORK_KWARGS = {
    "num_maskformer_stages": 5,
    "query_dim": 2048,
    "decoder_layer": 4,
    "text_embedding_dim": 2560,
    "num_heads": 8,
    "project_to_decoder_hidden_dim": 2048,
    "num_prompts": 1,
    "bidirectional_layers": 6,
}


class CerviTextSegTrainer(nnUNetTrainer):
    """
    CerviTextSeg trainer with two-way cross-attention and concat fusion.

    Handles text-prompted segmentation with:
    - Pre-computed and cached text embeddings
    - Custom sigmoid BCE + Dice loss for binary per-prompt segmentation
    - DDP-safe embedding precomputation for multi-GPU training
    """

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device('cuda')
    ):
        """
        Signature must match nnUNetTrainer.__init__ exactly.
        CerviTextSeg settings are defined as module constants above.
        """
        # nnUNet saves my_init_kwargs as JSON, but torch.device is not
        # JSON serializable. Convert to string first.
        if isinstance(device, torch.device):
            if device.type == 'cuda':
                device = torch.device(type='cuda', index=device.index if device.index is not None else 0)
            else:
                device = torch.device(device.type)

        super().__init__(plans, configuration, fold, dataset_json, device=device)

        # CerviTextSeg settings (from module constants)
        self.text_prompts_file = None  # auto-discovered
        self.text_encoding_model = CERVITEXTSEG_TEXT_ENCODING_MODEL
        self.num_prompts = CERVITEXTSEG_NUM_PROMPTS
        self.pretrained_embeddings = CERVITEXTSEG_PRETRAINED_EMBEDDINGS
        self._loaded_text_embedding_cache_from_disk = False
        self.voxtell_overrides = dict(CERVITEXTSEG_NETWORK_KWARGS)
        self._disable_compile_for_memory_stability = True
        self._use_find_unused_parameters = True

    def initialize(self):
        """Initialize CerviTextSeg and optionally re-wrap DDP for unused params."""
        super().initialize()

        if self.is_ddp and self._use_find_unused_parameters and hasattr(self.network, 'module'):
            from torch.nn.parallel import DistributedDataParallel as DDP
            self.network = DDP(
                self.network.module,
                device_ids=[self.local_rank],
                find_unused_parameters=True,
            )
            self.print_to_log_file("DDP re-wrapped with find_unused_parameters=True")

        # Load text prompts
        self.text_prompts_dict = self._load_text_prompts()
        self.text_embedding_cache = {}

        # Load pre-computed embeddings if provided
        if self.pretrained_embeddings and os.path.exists(self.pretrained_embeddings):
            self.print_to_log_file(f"Loading pre-computed embeddings from {self.pretrained_embeddings}")
            self.text_embedding_cache = torch.load(self.pretrained_embeddings, map_location='cpu')
            self._loaded_text_embedding_cache_from_disk = True

        # Prefer an existing per-run cache so resumed/multi-GPU training can
        # directly reuse embeddings without rebuilding the text encoder.
        emb_cache_path = self._get_embedding_cache_path()
        if not self.text_embedding_cache and os.path.exists(emb_cache_path):
            self.print_to_log_file(f"Found existing text embedding cache at {emb_cache_path}")
            self.text_embedding_cache = torch.load(emb_cache_path, map_location='cpu')
            self._loaded_text_embedding_cache_from_disk = True

        # Load pretrained weights with partial key/shape matching when requested.
        if CERVITEXTSEG_PRETRAINED_WEIGHTS and os.path.exists(CERVITEXTSEG_PRETRAINED_WEIGHTS):
            self._load_pretrained_weights_partial(CERVITEXTSEG_PRETRAINED_WEIGHTS)

    def _do_i_compile(self):
        """Disable torch.compile for this trainer variant to avoid RAM growth."""
        if getattr(self, "_disable_compile_for_memory_stability", False):
            return False
        return super()._do_i_compile()

    def _get_embedding_cache_path(self) -> str:
        return os.path.join(self.output_folder, '_text_embeddings_cache.pt')

    # ------------------------------------------------------------------
    # Pretrained weight loading (partial match)
    # ------------------------------------------------------------------

    def _load_pretrained_weights_partial(self, checkpoint_path: str):
        """
        Load pretrained VoxTell weights with partial key/shape matching.

        The pretrained model (voxtell_v1.1) may have different architecture
        (e.g., isotropic strides) from the current dataset's plans (anisotropic).
        This method loads only keys that match in both name and shape,
        skipping mismatched ones.

        Handles key prefix differences: pretrained keys like 'encoder.stem...'
        are matched against current model keys like 'voxtell.encoder.stem...'.
        """
        self.print_to_log_file(f"Loading pretrained weights from {checkpoint_path}")

        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        pretrained_dict = saved['network_weights']

        # Get the actual network module (unwrap DDP if needed)
        if hasattr(self.network, 'module'):
            mod = self.network.module
        else:
            mod = self.network

        model_dict = mod.state_dict()

        # Build mapping: pretrained_key -> model_key
        # Pretrained: 'encoder.stem...' -> Model: 'voxtell.encoder.stem...'
        pretrained_to_model = {}
        for pk in pretrained_dict:
            for mk in model_dict:
                if mk == pk or mk == f'voxtell.{pk}':
                    pretrained_to_model[pk] = mk
                    break

        loaded_keys = []
        skipped_shape = []
        skipped_missing = []

        for pk, pv in pretrained_dict.items():
            # Skip segmentation layers (dataset-specific output heads)
            if '.seg_layers.' in pk:
                continue
            if pk in pretrained_to_model:
                mk = pretrained_to_model[pk]
                if model_dict[mk].shape == pv.shape:
                    model_dict[mk] = pv
                    loaded_keys.append(mk)
                else:
                    skipped_shape.append((mk, pv.shape, model_dict[mk].shape))
            else:
                skipped_missing.append(pk)

        mod.load_state_dict(model_dict)

        # Log summary
        total_pretrained = len([k for k in pretrained_dict if '.seg_layers.' not in k])
        self.print_to_log_file(
            f"Pretrained weights: {len(loaded_keys)}/{total_pretrained} keys loaded, "
            f"{len(skipped_shape)} shape-mismatched, {len(skipped_missing)} not in current model"
        )
        if skipped_shape:
            self.print_to_log_file("Shape-mismatched keys (first 10):")
            for k, ps, ms in skipped_shape[:10]:
                self.print_to_log_file(f"  {k}: pretrained {list(ps)} vs current {list(ms)}")

    # ------------------------------------------------------------------
    # Text prompt & embedding management
    # ------------------------------------------------------------------

    def _load_text_prompts(self) -> dict:
        """Load text prompts from JSON file, auto-discovering location."""
        if self.text_prompts_file is None:
            dataset_name = self.plans_manager.dataset_name if hasattr(self, 'plans_manager') else ''
            search_paths = []

            raw_base = os.environ.get('nnUNet_raw', '')
            if raw_base and dataset_name:
                search_paths.append(os.path.join(raw_base, dataset_name, 'text_prompts.json'))

            prepro_base = os.environ.get('nnUNet_preprocessed', '')
            if prepro_base and dataset_name:
                search_paths.append(os.path.join(prepro_base, dataset_name, 'text_prompts.json'))

            for path in search_paths:
                if os.path.exists(path):
                    self.text_prompts_file = path
                    self.print_to_log_file(f"Found text_prompts.json at {path}")
                    break

        if self.text_prompts_file and os.path.exists(self.text_prompts_file):
            with open(self.text_prompts_file, 'r') as f:
                text_prompts = json.load(f)
            self.print_to_log_file(f"Loaded {len(text_prompts)} cases with text prompts")
            return text_prompts
        else:
            self.print_to_log_file("WARNING: No text_prompts.json found. Using dummy prompts.")
            return {}

    def _get_text_embeddings_for_case(self, case_id: str) -> torch.Tensor:
        """Get text embeddings for a case. Returns (1, N, 1, D) on self.device."""
        case_id_clean = os.path.basename(str(case_id))
        case_id_clean = case_id_clean.replace('.nii.gz', '').replace('.npy', '')

        # Check cache (move from CPU to GPU)
        if case_id_clean in self.text_embedding_cache:
            return self.text_embedding_cache[case_id_clean].to(self.device)

        # Try partial match (move from CPU to GPU)
        for cached_key in self.text_embedding_cache:
            if case_id_clean in cached_key or cached_key in case_id_clean:
                return self.text_embedding_cache[cached_key].to(self.device)

        # Get text prompts for this case
        prompts = None
        if case_id_clean in self.text_prompts_dict:
            prompts = self.text_prompts_dict[case_id_clean][:self.num_prompts]
        else:
            for key in self.text_prompts_dict:
                if case_id_clean in key or key in case_id_clean:
                    prompts = self.text_prompts_dict[key][:self.num_prompts]
                    break

        if prompts is None:
            self.print_to_log_file(f"WARNING: No prompt for case {case_id_clean}, using default CTV prompt")
            prompts = ["clinical target volume"]

        # Pad or trim to num_prompts
        while len(prompts) < self.num_prompts:
            prompts = prompts + prompts
        prompts = prompts[:self.num_prompts]

        # Compute embeddings on GPU (faster), then cache on CPU
        from cervitextseg.utils.text_embedding_utils import get_text_embeddings
        embeddings = get_text_embeddings(
            text_prompts=prompts,
            model_name=self.text_encoding_model,
            device=self.device,  # Compute on GPU for speed
            target_dim=None,
        )

        # Cache on CPU
        self.text_embedding_cache[case_id_clean] = embeddings.detach().cpu()
        return embeddings

    def _build_text_embeddings_batch(self, case_ids: list) -> torch.Tensor:
        """Build text embeddings for a batch of case IDs -> (B, N, 1, D)."""
        batch_embeddings = []
        for case_id in case_ids:
            if case_id is not None:
                emb = self._get_text_embeddings_for_case(case_id)
            else:
                if self.text_embedding_cache:
                    first_key = next(iter(self.text_embedding_cache))
                    emb = self.text_embedding_cache[first_key].to(self.device)
                else:
                    emb = self._get_default_embedding()
            batch_embeddings.append(emb)
        return torch.cat(batch_embeddings, dim=0)

    def _get_default_embedding(self) -> torch.Tensor:
        """Get default CTV text embedding as fallback."""
        prompts = ["clinical target volume"]
        while len(prompts) < self.num_prompts:
            prompts = prompts + prompts
        prompts = prompts[:self.num_prompts]

        from cervitextseg.utils.text_embedding_utils import get_text_embeddings
        return get_text_embeddings(
            text_prompts=prompts,
            model_name=self.text_encoding_model,
            device=self.device,
            target_dim=None,
        )

    def _get_network_expected_text_embedding_dim(self) -> Union[int, None]:
        """Read the text embedding input dim expected by the current network."""
        network = self.network.module if hasattr(self.network, 'module') else self.network

        candidates = [
            getattr(network, 'voxtell', None),
            network,
        ]
        for candidate in candidates:
            if candidate is None:
                continue
            project_text_embed = getattr(candidate, 'project_text_embed', None)
            if project_text_embed is None:
                continue
            first_layer = project_text_embed[0] if len(project_text_embed) > 0 else None
            in_features = getattr(first_layer, 'in_features', None)
            if in_features is not None:
                return int(in_features)
        return None

    def _log_text_embedding_compatibility(self):
        """
        Log the network-expected text embedding dim and the actual dim produced
        by the current text encoder pipeline. This helps catch mismatches early.
        """
        expected_dim = self._get_network_expected_text_embedding_dim()
        self.print_to_log_file(f"Network expects text embedding dim: {expected_dim}")

        prompts = None
        if self.text_prompts_dict:
            first_key = next(iter(self.text_prompts_dict))
            prompts = self.text_prompts_dict[first_key][:self.num_prompts]
            self.print_to_log_file(f"Checking text encoder output using case: {first_key}")
        if not prompts:
            prompts = ["clinical target volume"]

        while len(prompts) < self.num_prompts:
            prompts = prompts + prompts
        prompts = prompts[:self.num_prompts]

        from cervitextseg.utils.text_embedding_utils import get_text_embeddings
        sample_embeddings = get_text_embeddings(
            text_prompts=prompts,
            model_name=self.text_encoding_model,
            device=self.device,
            target_dim=None,
        )
        actual_shape = tuple(sample_embeddings.shape)
        actual_dim = int(sample_embeddings.shape[-1])
        self.print_to_log_file(
            f"Text encoder produced embedding shape: {actual_shape} (last dim={actual_dim})"
        )
        if expected_dim is not None and expected_dim != actual_dim:
            self.print_to_log_file(
                f"WARNING: Text embedding dim mismatch detected. "
                f"Network expects {expected_dim}, but text encoder produces {actual_dim}."
            )
        else:
            self.print_to_log_file("Text embedding dim check passed.")

    # ------------------------------------------------------------------
    # Network & Loss
    # ------------------------------------------------------------------

    def build_network_architecture(
        self,
        architecture_class_name: str,
        arch_init_kwargs: dict,
        arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True
    ) -> nn.Module:
        """Build the fixed CerviTextSeg BiCrossTwoWayConcat architecture."""
        from cervitextseg.training.network import build_cervitextseg_network

        self.print_to_log_file("Building CerviTextSeg network architecture")
        self.print_to_log_file(f"CerviTextSeg overrides: {self.voxtell_overrides}")
        return build_cervitextseg_network(
            input_channels=num_input_channels,
            num_output_channels=num_output_channels,
            plans=self.plans_manager.plans,
            dataset_json=self.dataset_json,
            configuration=self.configuration_name,
            deep_supervision=enable_deep_supervision,
            voxtell_overrides=self.voxtell_overrides,
        )

    def _build_loss(self):
        """Build VoxTell-specific loss: sigmoid BCE + Dice with deep supervision."""
        use_ds = self.enable_deep_supervision
        loss = build_voxtell_loss(
            loss_type='combined',
            dice_weight=0.5,
            bce_weight=0.5,
            deep_supervision=use_ds,
        )
        if use_ds:
            self.print_to_log_file("Using VoxTell loss with deep supervision")
        else:
            self.print_to_log_file("Using VoxTell combined loss (Dice + BCE)")
        return loss

    # ------------------------------------------------------------------
    # Label handling
    # ------------------------------------------------------------------

    def _expand_label_for_prompts(
        self,
        target,
        num_prompts: int
    ):
        """
        Expand label to match model output: (B,1,D,H,W) -> (B,N,D,H,W).
        Handles both single tensor and list of tensors (nnUNet deep supervision).
        """
        if isinstance(target, list):
            return [self._expand_single_label(t, num_prompts) for t in target]
        return self._expand_single_label(target, num_prompts)

    def _expand_single_label(self, target: torch.Tensor, num_prompts: int) -> torch.Tensor:
        """Expand a single label tensor."""
        if target.ndim == 5 and target.shape[1] == 1:
            target = target.squeeze(1)
        elif target.ndim == 5 and target.shape[1] > 1:
            target = target[:, 1]
        target = target.unsqueeze(1).expand(-1, num_prompts, -1, -1, -1)
        return target.float()

    # ------------------------------------------------------------------
    # Forward helper
    # ------------------------------------------------------------------

    def _forward_voxtell(self, data: torch.Tensor, text_embeddings: torch.Tensor):
        """Run forward pass through VoxTell network."""
        network = self.network.module if hasattr(self.network, 'module') else self.network
        if hasattr(network, 'forward_with_text_prompts') or hasattr(network, 'voxtell'):
            return network(data, text_embeddings)
        else:
            return self.network(data)

    # ------------------------------------------------------------------
    # Training lifecycle hooks
    # ------------------------------------------------------------------

    def on_train_start(self):
        """Called at the start of training. Pre-compute embeddings (DDP-safe)."""
        super().on_train_start()

        self.print_to_log_file("=" * 80)
        self.print_to_log_file("CerviTextSeg Training")
        self.print_to_log_file("=" * 80)
        self.print_to_log_file(f"Text encoding model: {self.text_encoding_model}")
        self.print_to_log_file(f"Number of prompts per case: {self.num_prompts}")
        self.print_to_log_file(f"Text prompts loaded: {len(self.text_prompts_dict)} cases")
        self.print_to_log_file(f"DDP: {self.is_ddp}")
        if self.text_embedding_cache:
            self.print_to_log_file(
                f"Text embedding cache already loaded: {len(self.text_embedding_cache)} cases"
            )
        # In DDP we only run text-encoder sanity check on rank 0 to avoid
        # loading the embedding model on all ranks.
        if self._loaded_text_embedding_cache_from_disk:
            self.print_to_log_file(
                "Skip text-encoder sanity check because a cached embedding file "
                "has already been loaded."
            )
        elif (not self.is_ddp) or self.local_rank == 0:
            self._log_text_embedding_compatibility()
        elif self.is_ddp:
            self.print_to_log_file(
                f"Rank {self.local_rank}: Skip text-encoder sanity check "
                "(rank 0 will precompute embeddings on single GPU)."
            )

        # Pre-compute all text embeddings (DDP-safe)
        if self.text_prompts_dict and not self.text_embedding_cache:
            self._ddp_safe_precompute_embeddings()
            self.print_to_log_file(f"Cached embeddings for {len(self.text_embedding_cache)} cases")

        self.print_to_log_file("=" * 80)

    def _ddp_safe_precompute_embeddings(self):
        """
        DDP-safe: only rank 0 computes, saves to shared file,
        other ranks load from file.
        """
        from cervitextseg.utils.text_embedding_utils import get_text_embeddings

        is_main = not self.is_ddp or self.local_rank == 0
        emb_cache_path = self._get_embedding_cache_path()

        if is_main:
            if os.path.exists(emb_cache_path):
                self.print_to_log_file(f"Rank 0: Found existing embedding cache, loading: {emb_cache_path}")
                self.text_embedding_cache = torch.load(emb_cache_path, map_location='cpu')
            else:
                self.print_to_log_file("Rank 0: Pre-computing text embeddings on single GPU...")
                precompute_device = torch.device('cuda:0') if torch.cuda.is_available() else self.device
                self.print_to_log_file(f"Precompute device: {precompute_device}")

                # Group by unique prompts
                unique_prompts = {}
                for case_id, prompts in self.text_prompts_dict.items():
                    prompt_key = tuple(prompts[:self.num_prompts])
                    if prompt_key not in unique_prompts:
                        unique_prompts[prompt_key] = []
                    unique_prompts[prompt_key].append(case_id)

                self.print_to_log_file(
                    f"Found {len(unique_prompts)} unique prompt sets across "
                    f"{len(self.text_prompts_dict)} cases"
                )

                n_unique = len(unique_prompts)
                for i, (prompt_key, case_ids) in enumerate(unique_prompts.items()):
                    prompts = list(prompt_key)
                    while len(prompts) < self.num_prompts:
                        prompts = prompts + prompts
                    prompts = prompts[:self.num_prompts]

                    self.print_to_log_file(
                        f"  [{i+1}/{n_unique}] Computing: {prompts[0][:80]}..."
                    )

                    is_last = (i == n_unique - 1)
                    embeddings = get_text_embeddings(
                        text_prompts=prompts,
                        model_name=self.text_encoding_model,
                        device=precompute_device,
                        target_dim=None,
                        keep_model_loaded=not is_last,
                    )

                    for case_id in case_ids:
                        self.text_embedding_cache[case_id] = embeddings.cpu()

                # Save to shared file
                os.makedirs(self.output_folder, exist_ok=True)
                torch.save(self.text_embedding_cache, emb_cache_path)
                self.print_to_log_file(f"Saved embeddings cache to {emb_cache_path}")
                self._loaded_text_embedding_cache_from_disk = True

        # Synchronize
        if self.is_ddp:
            torch.distributed.barrier()

        # Non-main ranks load from file
        if not is_main:
            self.print_to_log_file(f"Rank {self.local_rank}: Loading embeddings from {emb_cache_path}")
            self.text_embedding_cache = torch.load(emb_cache_path, map_location='cpu')
            self.print_to_log_file(f"Loaded {len(self.text_embedding_cache)} embeddings")
            self._loaded_text_embedding_cache_from_disk = True

    # ------------------------------------------------------------------
    # Train / Validation steps
    # ------------------------------------------------------------------

    def train_step(self, batch: dict) -> dict:
        """Single training step with text embeddings."""
        data = batch['data'].to(self.device, non_blocking=True)
        target = batch['target']
        if isinstance(target, list):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)

        # Get case identifiers (nnUNet uses 'keys' in batch)
        case_ids = batch.get('keys', batch.get('case_id', [None] * data.shape[0]))
        if isinstance(case_ids, str):
            case_ids = [case_ids]

        text_embeddings = self._build_text_embeddings_batch(case_ids)

        self.optimizer.zero_grad(set_to_none=True)

        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else _dummy_context():
            output = self._forward_voxtell(data, text_embeddings)

            if isinstance(output, list):
                actual_num_prompts = output[0].shape[1]
            else:
                actual_num_prompts = output.shape[1]

            target_expanded = self._expand_label_for_prompts(target, actual_num_prompts)
            l = self.loss(output, target_expanded)

        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        # IMPORTANT: Free text embeddings from GPU memory to prevent accumulation
        del text_embeddings
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

        return {'loss': l.detach().cpu().numpy()}

    def validation_step(self, batch: dict) -> dict:
        """Single validation step with text embeddings and Dice computation."""
        data = batch['data'].to(self.device, non_blocking=True)
        target = batch['target']
        if isinstance(target, list):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)

        case_ids = batch.get('keys', batch.get('case_id', [None] * data.shape[0]))
        if isinstance(case_ids, str):
            case_ids = [case_ids]
        text_embeddings = self._build_text_embeddings_batch(case_ids)

        with torch.no_grad():
            with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else _dummy_context():
                output = self._forward_voxtell(data, text_embeddings)

                if isinstance(output, list):
                    actual_num_prompts = output[0].shape[1]
                    output_for_eval = output[0]
                else:
                    actual_num_prompts = output.shape[1]
                    output_for_eval = output

                target_expanded = self._expand_label_for_prompts(target, actual_num_prompts)
                l = self.loss(output, target_expanded)

        # Online Dice evaluation (first prompt is representative)
        pred_sigmoid = torch.sigmoid(output_for_eval[:, 0:1].float())
        pred_binary = (pred_sigmoid > 0.5).float()

        if isinstance(target, list):
            target_for_eval = target[0]
        else:
            target_for_eval = target
        if target_for_eval.ndim == 5 and target_for_eval.shape[1] == 1:
            target_binary = (target_for_eval > 0).float()
        elif target_for_eval.ndim == 5:
            target_binary = (target_for_eval[:, 1:2] > 0).float()
        else:
            target_binary = (target_for_eval > 0).float()

        tp = (pred_binary * target_binary).sum(dim=(2, 3, 4))
        fp = (pred_binary * (1 - target_binary)).sum(dim=(2, 3, 4))
        fn = ((1 - pred_binary) * target_binary).sum(dim=(2, 3, 4))

        # IMPORTANT: Free text embeddings from GPU memory to prevent accumulation
        del text_embeddings, output, output_for_eval
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

        return {
            'loss': l.detach().cpu().numpy(),
            'tp': tp.detach().cpu().numpy(),
            'fp': fp.detach().cpu().numpy(),
            'fn': fn.detach().cpu().numpy(),
        }

    def on_validation_epoch_end(self, val_outputs: list):
        """Compute validation Dice (DDP-safe aggregation) and log to nnUNet logger."""
        losses = [o['loss'] for o in val_outputs]
        mean_loss = np.mean(losses)

        tp_total = sum([o['tp'].sum() for o in val_outputs])
        fp_total = sum([o['fp'].sum() for o in val_outputs])
        fn_total = sum([o['fn'].sum() for o in val_outputs])

        if self.is_ddp:
            import torch.distributed as dist
            stats = torch.tensor(
                [tp_total, fp_total, fn_total, mean_loss * len(losses), len(losses)],
                dtype=torch.float64, device=self.device
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            tp_total = stats[0].item()
            fp_total = stats[1].item()
            fn_total = stats[1].item()
            fn_total = stats[2].item()
            mean_loss = stats[3].item() / stats[4].item()

        dice = (2 * tp_total) / (2 * tp_total + fp_total + fn_total + 1e-8)

        # Log to nnUNet's logger so on_epoch_end can find val_losses, mean_fg_dice etc.
        self.logger.log('val_losses', mean_loss, self.current_epoch)
        self.logger.log('mean_fg_dice', dice, self.current_epoch)
        self.logger.log('dice_per_class_or_region', [dice], self.current_epoch)

        if not self.is_ddp or self.local_rank == 0:
            self.print_to_log_file(
                f"Epoch {self.current_epoch}: val_loss={mean_loss:.4f}, val_dice={dice:.4f}"
            )


class _dummy_context:
    """No-op context manager for non-CUDA devices."""
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass

