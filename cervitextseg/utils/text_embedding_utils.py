"""
Text embedding utilities for CerviTextSeg training.

This module provides functions to compute text embeddings using various models.
"""

import os
from typing import List, Optional, Union

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# Global model cache to avoid reloading
_model_cache = {}
TARGET_TEXT_EMBEDDING_DIM = 1024

def get_text_embeddings(
    text_prompts: List[str],
    model_name: str = 'Qwen3-Embedding-4B',
    device: Union[str, torch.device] = 'cuda:0',
    instruction: str = None,
    keep_model_loaded: bool = False,
    target_dim: Optional[int] = TARGET_TEXT_EMBEDDING_DIM
) -> torch.Tensor:
    """
    Compute text embeddings for the given prompts.

    Args:
        text_prompts: List of text prompts
        model_name: Name of the text encoding model
        device: Device to run inference on
        instruction: Optional instruction to prepend to each prompt
        keep_model_loaded: If False, unload model from GPU after computing embeddings to save memory
        target_dim: Target embedding width. If None, keep the encoder's raw output width.

    Returns:
        Text embeddings tensor of shape (1, N, 1, D) where N is number of prompts
    """
    # Set HuggingFace mirror if in China
    if 'HF_ENDPOINT' not in os.environ:
        os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

    # Use cached model if available
    cache_key = f"{model_name}_{device}"
    if cache_key not in _model_cache:
        print(f"Loading text embedding model: {model_name}")
        _model_cache[cache_key] = {
            'model': AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True
            ).to(device),
            'tokenizer': AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
        }
        _model_cache[cache_key]['model'].eval()

    model = _model_cache[cache_key]['model']
    tokenizer = _model_cache[cache_key]['tokenizer']

    # Prepare text with instruction if provided
    if instruction is None:
        instruction = 'Given an anatomical term query, retrieve the precise anatomical entity and location it represents'

    text_with_instruction = []
    for prompt in text_prompts:
        text_with_instruction.append(
            f'Instruct: {instruction}\nQuery: {prompt}'
        )

    # Tokenize
    inputs = tokenizer(
        text_with_instruction,
        padding=True,
        return_tensors='pt'
    ).to(device)

    # Compute embeddings
    with torch.no_grad():
        outputs = model(**inputs)
        # Use last token pooling
        embeddings = last_token_pool(
            outputs.last_hidden_state,
            inputs['attention_mask']
        )

    # Normalize embeddings
    embeddings = F.normalize(embeddings, p=2, dim=-1)

    if target_dim is not None:
        # Compatibility shim: some training pipelines in this project expect
        # a fixed text embedding width (default 1024), while Qwen3-Embedding-4B
        # produces 2560-d hidden states.
        if embeddings.shape[-1] > target_dim:
            embeddings = embeddings[..., :target_dim]
        elif embeddings.shape[-1] < target_dim:
            raise RuntimeError(
                f"Text embedding dim {embeddings.shape[-1]} is smaller than required "
                f"{target_dim}."
            )

    # Reshape to (1, N, 1, D) for CerviTextSeg
    embeddings = embeddings.unsqueeze(0).unsqueeze(2)

    # IMPORTANT: Free model from GPU memory after computing embeddings
    if not keep_model_loaded and cache_key in _model_cache:
        print(f"Unloading text embedding model from {device} to free memory")
        _model_cache[cache_key]['model'] = _model_cache[cache_key]['model'].cpu()
        torch.cuda.empty_cache()
        del _model_cache[cache_key]
        torch.cuda.empty_cache()

    return embeddings


def last_token_pool(
    last_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor
) -> torch.Tensor:
    """
    Pool using the last token's hidden state.

    Args:
        last_hidden_states: Hidden states from last layer
        attention_mask: Attention mask

    Returns:
        Pooled embeddings
    """
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths
        ]


def batch_get_embeddings(
    text_prompts_list: List[List[str]],
    model_name: str = 'Qwen3-Embedding-4B',
    device: Union[str, torch.device] = 'cuda:0',
    batch_size: int = 8
) -> List[torch.Tensor]:
    """
    Compute embeddings for multiple batches of prompts.

    Args:
        text_prompts_list: List of text prompt lists
        model_name: Name of the text encoding model
        device: Device to run inference on
        batch_size: Batch size for embedding computation

    Returns:
        List of embedding tensors
    """
    all_embeddings = []

    # Load model once
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True
    ).to(device)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )

    model.eval()

    instruction = 'Given an anatomical term query, retrieve the precise anatomical entity and location it represents'

    for prompts in text_prompts_list:
        # Prepare text
        text_with_instruction = []
        for prompt in prompts:
            text_with_instruction.append(
                f'Instruct: {instruction}\nQuery: {prompt}'
            )

        # Tokenize
        inputs = tokenizer(
            text_with_instruction,
            padding=True,
            return_tensors='pt'
        ).to(device)

        # Compute embeddings
        with torch.no_grad():
            outputs = model(**inputs)
            embeddings = last_token_pool(
                outputs.last_hidden_state,
                inputs['attention_mask']
            )

        # Normalize and reshape
        embeddings = F.normalize(embeddings, p=2, dim=-1)
        embeddings = embeddings.unsqueeze(0).unsqueeze(2)
        all_embeddings.append(embeddings)

    return all_embeddings


def preload_all_text_embeddings(
    text_prompts_file: str,
    model_name: str = 'Qwen3-Embedding-4B',
    device: Union[str, torch.device] = 'cuda:0',
    output_file: str = None
) -> dict:
    """
    Pre-compute and save text embeddings for all cases.

    Args:
        text_prompts_file: Path to text_prompts.json
        model_name: Name of the text encoding model
        device: Device to run inference on
        output_file: Path to save embeddings (.pt file)

    Returns:
        Dictionary mapping case IDs to embeddings
    """
    import json

    # Load text prompts
    with open(text_prompts_file, 'r') as f:
        text_prompts_dict = json.load(f)

    all_embeddings = {}

    # Process each case
    for case_id, prompts in text_prompts_dict.items():
        print(f"Computing embeddings for {case_id}...")
        embeddings = get_text_embeddings(
            text_prompts=prompts,
            model_name=model_name,
            device=device
        )
        all_embeddings[case_id] = embeddings.cpu()  # Move to CPU to save GPU memory

    # Save to file if specified
    if output_file:
        torch.save(all_embeddings, output_file)
        print(f"Saved embeddings to {output_file}")

    return all_embeddings


def load_precomputed_embeddings(
    embeddings_file: str,
    device: Union[str, torch.device] = 'cuda:0'
) -> dict:
    """
    Load pre-computed text embeddings from file.

    Args:
        embeddings_file: Path to embeddings file (.pt)
        device: Device to load embeddings to

    Returns:
        Dictionary mapping case IDs to embeddings
    """
    embeddings = torch.load(embeddings_file, map_location=device)
    return embeddings
