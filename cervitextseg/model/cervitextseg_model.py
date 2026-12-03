"""
Text prompt decoder implementation for VoxTell.

Code modified from DETR transformer:
https://github.com/facebookresearch/detr
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""

import copy
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn, Tensor


class TransformerDecoder(nn.Module):
    """
    Transformer decoder consisting of multiple decoder layers.
    
    This decoder processes target sequences with attention to memory (encoder output),
    optionally returning intermediate layer outputs. It receives the text prompt embeddings
    as queries and attends to image features from the encoder. It outputs refined text-image
    fused features for segmentation mask prediction.
    
    Args:
        decoder_layer: A single transformer decoder layer to be cloned.
        num_layers: Number of decoder layers to stack.
        norm: Optional normalization layer applied to the final output.
        return_intermediate: If True, returns outputs from all layers stacked together.
    """

    def __init__(
        self,
        decoder_layer: nn.Module,
        num_layers: int,
        norm: Optional[nn.Module] = None,
        return_intermediate: bool = False
    ) -> None:
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None
    ) -> Union[Tensor, Tuple[Tensor, List[Tensor]]]:
        """
        Forward pass through all decoder layers.
        
        Args:
            tgt: Target sequence tensor of shape [T, B, C].
            memory: Memory (encoder output) tensor of shape [T, B, C].
            tgt_mask: Attention mask for target self-attention.
            memory_mask: Attention mask for cross-attention to memory.
            tgt_key_padding_mask: Padding mask for target keys.
            memory_key_padding_mask: Padding mask for memory keys.
            pos: Positional embeddings for memory.
            query_pos: Positional embeddings for queries.
            
        Returns:
            If return_intermediate is True, returns stacked intermediate outputs.
            Otherwise, returns tuple of (final_output, attention_weights_list).
        """
        output = tgt
        T, B, C = memory.shape
        intermediate = []
        atten_layers = []
        
        for n, layer in enumerate(self.layers):
            residual = True
            output, ws = layer(
                output, memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                pos=pos,
                query_pos=query_pos,
                residual=residual
            )
            atten_layers.append(ws)
            if self.return_intermediate:
                intermediate.append(self.norm(output))
                
        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)
        return output, atten_layers



class TransformerDecoderLayer(nn.Module):
    """
    Single transformer decoder layer with self-attention, cross-attention, and FFN.
    
    This layer implements:
    1. Self-attention on the target sequence
    2. Cross-attention between target and memory (image encoder output)
    3. Position-wise feed-forward network
    
    Args:
        d_model: Dimension of the model (embedding dimension).
        nhead: Number of attention heads.
        dim_feedforward: Dimension of the feedforward network.
        dropout: Dropout probability.
        activation: Activation function name ('relu', 'gelu', or 'glu').
        normalize_before: If True, applies layer norm before attention/FFN (pre-norm).
                         If False, applies after (post-norm).
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
        use_self_attention: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        
        # Feed-forward network
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        # Normalization layers
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Dropout layers
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before
        self.use_self_attention = use_self_attention
        
    def with_pos_embed(self, tensor: Tensor, pos: Optional[Tensor]) -> Tensor:
        """
        Add positional embeddings to tensor if provided.
        
        Args:
            tensor: Input tensor.
            pos: Optional positional embeddings to add.
            
        Returns:
            Tensor with positional embeddings added, or original tensor if pos is None.
        """
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
        residual: bool = True
    ) -> Tuple[Tensor, Tensor]:
        """
        Post-norm forward pass: attention/FFN first, then normalization.
        
        Args:
            tgt: Target sequence.
            memory: Memory (encoder output).
            tgt_mask: Self-attention mask for target.
            memory_mask: Cross-attention mask.
            tgt_key_padding_mask: Padding mask for target keys.
            memory_key_padding_mask: Padding mask for memory keys.
            pos: Positional embeddings for memory.
            query_pos: Positional embeddings for queries.
            residual: Whether to use residual connections.
            
        Returns:
            Tuple of (output_tensor, attention_weights).
        """
        if self.use_self_attention:
            q = k = self.with_pos_embed(tgt, query_pos)
            tgt2, ws = self.self_attn(
                q, k, value=tgt,
                attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask
            )
            if residual:
                tgt = tgt + self.dropout1(tgt2)
            else:
                tgt = self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2, ws = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask
        )

        # Cross-attention with residual connection
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        
        # Feed-forward network
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt, ws

    def forward_pre(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """
        Pre-norm forward pass: normalization first, then attention/FFN.
        
        Args:
            tgt: Target sequence.
            memory: Memory (encoder output).
            tgt_mask: Self-attention mask for target.
            memory_mask: Cross-attention mask.
            tgt_key_padding_mask: Padding mask for target keys.
            memory_key_padding_mask: Padding mask for memory keys.
            pos: Positional embeddings for memory.
            query_pos: Positional embeddings for queries.
            
        Returns:
            Tuple of (output_tensor, attention_weights).
        """
        if self.use_self_attention:
            tgt2 = self.norm1(tgt)
            q = k = self.with_pos_embed(tgt2, query_pos)
            tgt2, _ = self.self_attn(
                q, k, value=tgt2,
                attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask
            )
            tgt = tgt + self.dropout1(tgt2)

        tgt2 = self.norm2(tgt)
        tgt2, attn_weights = self.multihead_attn(
            query=self.with_pos_embed(tgt2, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask
        )
        tgt = tgt + self.dropout2(tgt2)
        
        # Feed-forward network with pre-norm
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt, attn_weights
    

    def forward_pre_selfattention(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """
        Alternative forward pass with cross-attention before self-attention.
        
        This variant applies operations in the order:
        1. Cross-attention (without normalization)
        2. Self-attention (with pre-norm)
        3. Feed-forward network (with pre-norm)
        
        Args:
            tgt: Target sequence.
            memory: Memory (encoder output).
            tgt_mask: Self-attention mask for target.
            memory_mask: Cross-attention mask.
            tgt_key_padding_mask: Padding mask for target keys.
            memory_key_padding_mask: Padding mask for memory keys.
            pos: Positional embeddings for memory.
            query_pos: Positional embeddings for queries.
            
        Returns:
            Tuple of (output_tensor, attention_weights).
        """
        # Cross-attention without pre-normalization
        tgt2, attn_weights = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask
        )
        tgt = tgt + tgt2
        
        # Self-attention with pre-norm
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2, ws = self.self_attn(q, k, value=tgt2)
        tgt = tgt + tgt2
        
        # Feed-forward network with pre-norm
        tgt2 = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + tgt2
        tgt = self.norm3(tgt)
        return tgt, attn_weights


    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
        residual: bool = True
    ) -> Tuple[Tensor, Tensor]:
        """
        Forward pass through the decoder layer.
        
        Dispatches to either pre-norm or post-norm variant based on configuration.
        
        Args:
            tgt: Target sequence.
            memory: Memory (encoder output).
            tgt_mask: Self-attention mask for target.
            memory_mask: Cross-attention mask.
            tgt_key_padding_mask: Padding mask for target keys.
            memory_key_padding_mask: Padding mask for memory keys.
            pos: Positional embeddings for memory.
            query_pos: Positional embeddings for queries.
            residual: Whether to use residual connections (used in post-norm variant).
            
        Returns:
            Tuple of (output_tensor, attention_weights).
        """
        if self.normalize_before:
            return self.forward_pre(
                tgt, memory, tgt_mask, memory_mask,
                tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos
            )
        return self.forward_post(
            tgt, memory, tgt_mask, memory_mask,
            tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos, residual
        )


def _get_clones(module: nn.Module, N: int) -> nn.ModuleList:
    """
    Create N identical copies of a module.
    
    Args:
        module: The module to clone.
        N: Number of clones to create.
        
    Returns:
        ModuleList containing N deep copies of the input module.
    """
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    """
    Return an activation function given a string identifier.
    
    Args:
        activation: Name of the activation function ('relu', 'gelu', or 'glu').
        
    Returns:
        The corresponding activation function.
        
    Raises:
        RuntimeError: If the activation name is not recognized.
    """
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")
import torch
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd

from typing import List, Type, Union, Tuple
from dynamic_network_architectures.building_blocks.helper import get_matching_convtransp
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.residual import BasicBlockD, BottleneckD
from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from dynamic_network_architectures.initialization.weight_init import InitWeights_He, init_last_bn_before_add_to_0
from einops import rearrange, repeat
from positional_encodings.torch_encodings import PositionalEncoding3D



class VoxTellModel(nn.Module):
    """
    VoxTell segmentation model with text-prompted decoder.
    
    This model combines a ResidualEncoder backbone with a transformer-based decoder
    that uses text embeddings to generate segmentation masks. It supports multi-stage
    decoding with optional deep supervision.
    
    Attributes:
        encoder: ResidualEncoder backbone for feature extraction.
        decoder: VoxTellDecoder for multi-scale feature decoding.
        transformer_decoder: Transformer for fusing text and image features.
        deep_supervision: Whether to return multi-scale predictions.
    """
    
    # Class constants for transformer architecture (text prompt decoder)
    TRANSFORMER_NUM_HEADS = 8
    TRANSFORMER_NUM_LAYERS = 6
    
    # Decoder configuration for different stages
    DECODER_CONFIGS = {
        0: {"channels": 32, "shape": (192, 192, 192)},
        1: {"channels": 64, "shape": (96, 96, 96)},
        2: {"channels": 128, "shape": (48, 48, 48)},
        3: {"channels": 256, "shape": (24, 24, 24)},
        4: {"channels": 320, "shape": (12, 12, 12)},
        5: {"channels": 320, "shape": (6, 6, 6)},
    }
    
    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: Type[_ConvNd],
        kernel_sizes: Union[int, List[int], Tuple[int, ...]],
        strides: Union[int, List[int], Tuple[int, ...]],
        n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
        conv_bias: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        deep_supervision: bool = False,
        block: Union[Type[BasicBlockD], Type[BottleneckD]] = BasicBlockD,
        bottleneck_channels: Union[int, List[int], Tuple[int, ...]] = None,
        stem_channels: int = None,
        # Text-prompted segmentation parameters
        num_maskformer_stages: int = 5,
        query_dim: int = 864,
        decoder_layer: int = 4,
        text_embedding_dim: int = 1024,
        num_heads: int = 1,
        project_to_decoder_hidden_dim: int = 432,
        use_decoder_self_attention: bool = False,
        use_final_seg_layer: bool = False,
    ) -> None:
        """
        Initialize the VoxTell model.
        
        Args:
            input_channels: Number of input channels.
            n_stages: Number of encoder stages.
            features_per_stage: Number of features at each stage.
            conv_op: Convolution operation type.
            kernel_sizes: Kernel sizes for convolutions.
            strides: Strides for downsampling.
            n_blocks_per_stage: Number of residual blocks per stage.
            n_conv_per_stage_decoder: Number of convolutions per stage.
            conv_bias: Whether to use bias in convolutions.
            norm_op: Normalization operation.
            norm_op_kwargs: Normalization operation keyword arguments.
            dropout_op: Dropout operation.
            dropout_op_kwargs: Dropout operation keyword arguments.
            nonlin: Non-linearity operation.
            nonlin_kwargs: Non-linearity keyword arguments.
            deep_supervision: Whether to use deep supervision.
            block: Residual block type (BasicBlockD or BottleneckD).
            bottleneck_channels: Channels in bottleneck layers.
            stem_channels: Channels in stem layer.
            num_maskformer_stages: Number of stages to fuse text-image embeddings in decoder.
            query_dim: Dimension of query embeddings.
            decoder_layer: Which decoder layer to use as memory for text prompt decoder (0-5).
            text_embedding_dim: Dimension of text embeddings.
            num_heads: Number of channels added per U-Net stage for mask embedding fusion.
            project_to_decoder_hidden_dim: Hidden dimension for projection to decoder.
        """
        super().__init__()
        if isinstance(n_blocks_per_stage, int):
            n_blocks_per_stage = [n_blocks_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)
        
        assert len(n_blocks_per_stage) == n_stages, (
            f"n_blocks_per_stage must have as many entries as we have resolution stages. "
            f"Expected: {n_stages}, got: {len(n_blocks_per_stage)} ({n_blocks_per_stage})"
        )
        assert len(n_conv_per_stage_decoder) == (n_stages - 1), (
            f"n_conv_per_stage_decoder must have one less entry than resolution stages. "
            f"Expected: {n_stages - 1}, got: {len(n_conv_per_stage_decoder)} ({n_conv_per_stage_decoder})"
        )
        if num_maskformer_stages != 5:
            assert not deep_supervision, (
                "Deep supervision is not supported for num_maskformer_stages != 5."
            )
        self.deep_supervision = deep_supervision
        self.num_heads = num_heads
        self.query_dim = query_dim
        self.project_to_decoder_hidden_dim = project_to_decoder_hidden_dim
        self.text_embedding_dim = text_embedding_dim
        self.use_final_seg_layer = use_final_seg_layer
        
        # Initialize encoder backbone
        self.encoder = ResidualEncoder(
            input_channels, n_stages, features_per_stage, conv_op, kernel_sizes, strides,
            n_blocks_per_stage, conv_bias, norm_op, norm_op_kwargs, dropout_op,
            dropout_op_kwargs, nonlin, nonlin_kwargs, block, bottleneck_channels,
            return_skips=True, disable_default_stem=False, stem_channels=stem_channels
        )
        
        # Initialize decoder
        self.decoder = VoxTellDecoder(
            self.encoder, 1, n_conv_per_stage_decoder, deep_supervision,
            num_maskformer_stages, num_heads=self.num_heads,
            use_final_seg_layer=use_final_seg_layer,
        )
        
        # Select decoder layer configuration
        self.selected_decoder_layer = decoder_layer
        if decoder_layer not in self.DECODER_CONFIGS:
            raise ValueError(
                f"decoder_layer must be in {list(self.DECODER_CONFIGS.keys())}, got {decoder_layer}"
            )
        selected_config = self.DECODER_CONFIGS[decoder_layer]
        
        h, w, d = selected_config["shape"]

        # Project bottleneck embeddings to query dimension
        self.project_bottleneck_embed = nn.Sequential(
            nn.Linear(selected_config["channels"], query_dim),
            nn.GELU(),
            nn.Linear(query_dim, query_dim),
        )

        # Project text embeddings to query dimension
        text_hidden_dim = 2048
        self.project_text_embed = nn.Sequential(
            nn.Linear(self.text_embedding_dim, text_hidden_dim),
            nn.GELU(),
            nn.Linear(text_hidden_dim, query_dim),
        )

        # Project decoder output to image channels for each mask-former stage
        self.project_to_decoder_channels = nn.ModuleList([
            nn.Sequential(
                nn.Linear(query_dim, self.project_to_decoder_hidden_dim),
                nn.GELU(),
                nn.Linear(
                    self.project_to_decoder_hidden_dim,
                    decoder_config["channels"] * self.num_heads
                    if stage_idx != 0 or use_final_seg_layer
                    else decoder_config["channels"]
                )
            )
            for stage_idx, decoder_config in enumerate(
                list(self.DECODER_CONFIGS.values())[:num_maskformer_stages]
            )
        ])
        
        # Note: positional encoding is generated dynamically in forward()
        # because actual feature map shape depends on input size
        self._pos_enc_fn = PositionalEncoding3D(query_dim)

        # Initialize transformer decoder for fusing text and image features (prompt decoder)
        transformer_layer = TransformerDecoderLayer(
            d_model=query_dim,
            nhead=self.TRANSFORMER_NUM_HEADS,
            normalize_before=True,
            use_self_attention=use_decoder_self_attention,
        )
        decoder_norm = nn.LayerNorm(query_dim)
        self.transformer_decoder = TransformerDecoder(
            decoder_layer=transformer_layer,
            num_layers=self.TRANSFORMER_NUM_LAYERS,
            norm=decoder_norm
        )

    def forward(
        self,
        img: torch.Tensor,
        text_embedding: torch.Tensor = None
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass through VoxTell model.
        
        Args:
            img: Input image tensor of shape (B, C, D, H, W).
            text_embedding: Pre-computed text embeddings of shape (B, N, D) where
                N is number of prompts and D is embedding dimension.
            
        Returns:
            If deep_supervision is False, returns single prediction tensor of shape (B, N, D, H, W).
            If deep_supervision is True, returns list of prediction tensors at different scales.
        """
        # Extract multi-scale features from encoder
        skips = self.encoder(img)

        # Select encoder features 
        selected_feature = skips[self.selected_decoder_layer]

        # Reshape and project features to query dimension
        # Shape: (B, C, D, H, W) -> (B, H, W, D, C) -> (B, H, W, D, query_dim)
        bottleneck_embed = rearrange(selected_feature, 'b c d h w -> b h w d c')
        bottleneck_embed = self.project_bottleneck_embed(bottleneck_embed)
        # Shape: (B, H, W, D, query_dim) -> (H*W*D, B, query_dim) for transformer
        bottleneck_embed = rearrange(bottleneck_embed, 'b h w d c -> (h w d) b c')

        # Remove singleton dimension from text embeddings and project
        # Shape: (B, N, 1, D) -> (B, N, D)
        text_embedding = text_embedding.squeeze(2)
        # Shape: (B, N, D) -> (N, B, D) as required by transformer decoder
        text_embed = repeat(text_embedding, 'b n dim -> n b dim')
        text_embed = self.project_text_embed(text_embed)

        # Fuse text and image features through transformer decoder
        # Output shape: (N, B, query_dim)
        # Dynamically generate positional encoding matching actual feature map size
        h, w, d = selected_feature.shape[2], selected_feature.shape[3], selected_feature.shape[4]
        pos_embed = self._pos_enc_fn(torch.zeros(1, h, w, d, self.query_dim, device=selected_feature.device))
        pos_embed = rearrange(pos_embed, 'b h w d c -> (h w d) b c')

        mask_embedding, _ = self.transformer_decoder(
            tgt=text_embed,
            memory=bottleneck_embed,
            pos=pos_embed,
            memory_key_padding_mask=None
        )
        # Shape: (N, B, query_dim) -> (B, N, query_dim)
        mask_embedding = repeat(mask_embedding, 'n b dim -> b n dim')

        # Project mask embeddings to decoder channel dimensions for each stage
        mask_embeddings = [
            projection(mask_embedding)
            for projection in self.project_to_decoder_channels
        ]

        # Generate segmentation outputs for each text prompt
        outs = []
        num_prompts = text_embedding.shape[1]
        for prompt_idx in range(num_prompts):
            # Extract embeddings for this prompt across all stages
            prompt_embeds = [m[:, prompt_idx:prompt_idx + 1] for m in mask_embeddings]
            outs.append(self.decoder(skips, prompt_embeds))
        
        # Concatenate outputs across prompts for each scale
        outs = [torch.cat(scale_outs, dim=1) for scale_outs in zip(*outs)]

        if not self.deep_supervision:
            outs = outs[0]

        return outs

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)
        init_last_bn_before_add_to_0(module)


class VoxTellDecoder(nn.Module):
    """
    Decoder for VoxTell with mask-embedding fusion.
    
    This decoder upsamples features from the encoder and fuses them with
    mask embeddings from text prompts at multiple scales. It supports
    deep supervision for multi-scale training.
    
    The decoder processes features from bottleneck to highest resolution,
    incorporating mask embeddings through einsum operations at each stage.
    """
    
    def __init__(
        self,
        encoder: Union[PlainConvEncoder, ResidualEncoder],
        num_classes: int,
        n_conv_per_stage: Union[int, Tuple[int, ...], List[int]],
        deep_supervision: bool,
        num_maskformer_stages: int = 5,
        nonlin_first: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        conv_bias: bool = None,
        num_heads: int = 1,
        use_final_seg_layer: bool = False,
    ) -> None:
        """
        Initialize VoxTell decoder.
        
        The decoder upsamples features from encoder stages and fuses them with
        mask embeddings. Each stage consists of:
        1) Transpose convolution to upsample lower resolution features
        2) Concatenation with skip connections from encoder
        3) Convolutional blocks to merge features
        4) Fusion with mask embeddings via einsum
        5) Optional segmentation output for deep supervision
        
        Args:
            encoder: Encoder module (PlainConvEncoder or ResidualEncoder).
            num_classes: Number of output classes (typically 1 for binary segmentation).
            n_conv_per_stage: Number of convolution blocks per decoder stage.
            deep_supervision: Whether to output predictions at multiple scales.
            num_maskformer_stages: Number of stages to fuse mask embeddings.
            nonlin_first: Whether to apply non-linearity before convolution.
            norm_op: Normalization operation (inherited from encoder if None).
            norm_op_kwargs: Normalization keyword arguments.
            dropout_op: Dropout operation (inherited from encoder if None).
            dropout_op_kwargs: Dropout keyword arguments.
            nonlin: Non-linearity operation (inherited from encoder if None).
            nonlin_kwargs: Non-linearity keyword arguments.
            conv_bias: Whether to use bias in convolutions (inherited from encoder if None).
            num_heads: Number of attention heads for mask embedding fusion.
        """
        super().__init__()
        self.deep_supervision = deep_supervision
        self.encoder = encoder
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.use_final_seg_layer = use_final_seg_layer
        
        n_stages_encoder = len(encoder.output_channels)
        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * (n_stages_encoder - 1)
        
        assert len(n_conv_per_stage) == n_stages_encoder - 1, (
            f"n_conv_per_stage must have one less entry than encoder stages. "
            f"Expected: {n_stages_encoder - 1}, got: {len(n_conv_per_stage)}"
        )

        # Inherit hyperparameters from encoder if not specified
        transpconv_op = get_matching_convtransp(conv_op=encoder.conv_op)
        conv_bias = encoder.conv_bias if conv_bias is None else conv_bias
        norm_op = encoder.norm_op if norm_op is None else norm_op
        norm_op_kwargs = encoder.norm_op_kwargs if norm_op_kwargs is None else norm_op_kwargs
        dropout_op = encoder.dropout_op if dropout_op is None else dropout_op
        dropout_op_kwargs = encoder.dropout_op_kwargs if dropout_op_kwargs is None else dropout_op_kwargs
        nonlin = encoder.nonlin if nonlin is None else nonlin
        nonlin_kwargs = encoder.nonlin_kwargs if nonlin_kwargs is None else nonlin_kwargs

        # Build decoder stages from bottleneck to highest resolution
        stages = []
        transpconvs = []
        seg_layers = []
        for stage_idx in range(1, n_stages_encoder):
            # Determine input channels: add num_heads for stages with mask embedding fusion
            if stage_idx <= n_stages_encoder - num_maskformer_stages:
                input_features_below = encoder.output_channels[-stage_idx]
            else:
                input_features_below = encoder.output_channels[-stage_idx] + num_heads
            
            input_features_skip = encoder.output_channels[-(stage_idx + 1)]
            stride_for_transpconv = encoder.strides[-stage_idx]
            
            # Transpose convolution for upsampling
            transpconvs.append(transpconv_op(
                input_features_below, input_features_skip,
                stride_for_transpconv, stride_for_transpconv,
                bias=conv_bias
            ))
            
            # Convolutional blocks for feature merging
            # Input features: 2x input_features_skip (concatenated skip + upsampled features)
            stages.append(StackedConvBlocks(
                n_conv_per_stage[stage_idx - 1], encoder.conv_op,
                2 * input_features_skip, input_features_skip,
                encoder.kernel_sizes[-(stage_idx + 1)], 1,
                conv_bias, norm_op, norm_op_kwargs,
                dropout_op, dropout_op_kwargs,
                nonlin, nonlin_kwargs, nonlin_first
            ))

            # Segmentation output layer (always built for parameter loading compatibility)
            # This allows models trained with deep_supervision=True to be loaded
            # for inference with deep_supervision=False
            seg_layers.append(encoder.conv_op(
                input_features_skip + num_heads, num_classes,
                1, 1, 0, bias=True
            ))

        self.stages = nn.ModuleList(stages)
        self.transpconvs = nn.ModuleList(transpconvs)
        self.seg_layers = nn.ModuleList(seg_layers)

    def forward(
        self,
        skips: List[torch.Tensor],
        mask_embeddings: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        """
        Forward pass through decoder with mask embedding fusion.
        
        Processes features from bottleneck to highest resolution, fusing
        mask embeddings at multiple stages via einsum operations.
        
        Args:
            skips: List of encoder skip connections in computation order.
                Last entry should be bottleneck features.
            mask_embeddings: List of mask embeddings for each decoder stage,
                in order from lowest to highest resolution.
                
        Returns:
            List of segmentation predictions. If deep_supervision=False,
            returns single-element list with highest resolution prediction.
            If deep_supervision=True, returns predictions at all scales
            from highest to lowest resolution.
        """
        lres_input = skips[-1]
        seg_outputs = []
        
        # Reverse mask embeddings to match decoder stage order (bottleneck first)
        mask_embeddings = mask_embeddings[::-1]
        
        for stage_idx in range(len(self.stages)):
            # Upsample and concatenate with skip connection
            x = self.transpconvs[stage_idx](lres_input)
            x = torch.cat((x, skips[-(stage_idx + 2)]), dim=1)
            x = self.stages[stage_idx](x)
            
            # Apply mask embedding fusion for relevant stages
            if stage_idx == (len(self.stages) - 1):
                if self.use_final_seg_layer:
                    final_mask_embedding = mask_embeddings[-1]
                    batch_size, _, _ = final_mask_embedding.shape
                    final_mask_embedding = final_mask_embedding.view(batch_size, self.num_heads, -1)
                    fusion_features = torch.einsum(
                        'b c h w d, b n c -> b n h w d',
                        x, final_mask_embedding
                    )
                    x = torch.cat((x, fusion_features), dim=1)
                    seg_outputs.append(self.seg_layers[stage_idx](x))
                else:
                    # Final stage: generate segmentation via einsum
                    # x: (B, C, H, W, D), mask_embeddings[-1]: (B, N, C)
                    # Output: (B, N, H, W, D)
                    seg_pred = torch.einsum('b c h w d, b n c -> b n h w d', x, mask_embeddings[-1])
                    seg_outputs.append(seg_pred)
            elif stage_idx >= len(self.stages) - len(mask_embeddings):
                # Intermediate stages with mask embedding fusion
                mask_embedding = mask_embeddings.pop(0)
                batch_size, _, channels = mask_embedding.shape
                
                # Reshape for multi-head fusion and compute attention-weighted features
                # Shape: (B, num_heads, C // num_heads)
                mask_embedding_reshaped = mask_embedding.view(batch_size, self.num_heads, -1)
                fusion_features = torch.einsum(
                    'b c h w d, b n c -> b n h w d',
                    x, mask_embedding_reshaped
                )
                
                # Concatenate fused features with spatial features
                x = torch.cat((x, fusion_features), dim=1)
                seg_outputs.append(self.seg_layers[stage_idx](x))
            
            lres_input = x

        # Reverse outputs to have highest resolution first
        seg_outputs = seg_outputs[::-1]

        if not self.deep_supervision:
            return seg_outputs[:1]
        else:
            return seg_outputs


if __name__ == "__main__":
    from einops import rearrange, repeat

if __name__ == "__main__":
    torch.manual_seed(0)

    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        device = torch.device("cuda:1")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    model = VoxTellModel(
        input_channels=1,
        n_stages=6,
        features_per_stage=[32, 64, 128, 256, 320, 320],
        conv_op=nn.Conv3d,
        kernel_sizes=[[3, 3, 3]] * 6,
        strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
        n_blocks_per_stage=[1, 1, 1, 1, 1, 1],
        n_conv_per_stage_decoder=[1, 1, 1, 1, 1],
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
        deep_supervision=True,
        num_maskformer_stages=5,
        query_dim=128,
        decoder_layer=4,
        text_embedding_dim=2560,
        num_heads=8,
        project_to_decoder_hidden_dim=128,
    ).to(device)
    model.eval()

    batch_size = 1
    num_prompts = 1
    # Keep the spatial size large enough so InstanceNorm3d never sees 1x1x1
    # after the successive downsampling stages in the encoder.
    image = torch.randn(batch_size, 1, 64, 64, 64, device=device)
    text_embedding = torch.randn(batch_size, num_prompts, 1, 2560, device=device)

    with torch.no_grad():
        print("\n=== Input ===")
        print(f"image shape: {tuple(image.shape)}")
        print(f"text_embedding shape: {tuple(text_embedding.shape)}")

        print("\n=== Encoder ===")
        skips = model.encoder(image)
        for idx, skip in enumerate(skips):
            print(f"skip[{idx}] shape: {tuple(skip.shape)}")

        selected_feature = skips[model.selected_decoder_layer]
        print(f"selected_feature shape: {tuple(selected_feature.shape)}")

        print("\n=== Image/Text Projection ===")
        bottleneck_embed = rearrange(selected_feature, "b c d h w -> b h w d c")
        bottleneck_embed = model.project_bottleneck_embed(bottleneck_embed)
        print(f"projected image feature shape: {tuple(bottleneck_embed.shape)}")
        bottleneck_embed = rearrange(bottleneck_embed, "b h w d c -> (h w d) b c")
        print(f"transformer memory shape: {tuple(bottleneck_embed.shape)}")

        squeezed_text = text_embedding.squeeze(2)
        print(f"squeezed text shape: {tuple(squeezed_text.shape)}")
        text_embed = repeat(squeezed_text, "b n dim -> n b dim")
        print(f"transformer text input before projection: {tuple(text_embed.shape)}")
        text_embed = model.project_text_embed(text_embed)
        print(f"transformer text input after projection: {tuple(text_embed.shape)}")

        print("\n=== Transformer Fusion ===")
        h, w, d = selected_feature.shape[2], selected_feature.shape[3], selected_feature.shape[4]
        pos_embed = model._pos_enc_fn(
            torch.zeros(1, h, w, d, model.query_dim, device=selected_feature.device)
        )
        pos_embed = rearrange(pos_embed, "b h w d c -> (h w d) b c")
        print(f"positional encoding shape: {tuple(pos_embed.shape)}")

        mask_embedding, _ = model.transformer_decoder(
            tgt=text_embed,
            memory=bottleneck_embed,
            pos=pos_embed,
            memory_key_padding_mask=None,
        )
        print(f"transformer output shape: {tuple(mask_embedding.shape)}")
        mask_embedding = repeat(mask_embedding, "n b dim -> b n dim")
        print(f"prompt-aware mask embedding shape: {tuple(mask_embedding.shape)}")

        mask_embeddings = [
            projection(mask_embedding)
            for projection in model.project_to_decoder_channels
        ]
        for idx, projected in enumerate(mask_embeddings):
            print(f"mask_embeddings[{idx}] shape: {tuple(projected.shape)}")

        print("\n=== Full Forward ===")
        output = model(image, text_embedding)
        if isinstance(output, list):
            for idx, out in enumerate(output):
                print(f"output[{idx}] shape: {tuple(out.shape)}")
        else:
            print(f"output shape: {tuple(output.shape)}")
"""Two-way cross-attention VoxTell variant.

This module leaves the original VoxTell model untouched.  Each interaction
block contains exactly two cross-attention operations, in the order:

    image queries text -> updated image
    text queries updated image -> updated text

The updated text stream is used by the original VoxTell decoder as the mask
embedding source.
"""

from typing import Tuple

import torch
from torch import nn
from einops import rearrange, repeat



class TwoWayCrossAttentionBlock(nn.Module):
    """One sequential two-way image-text interaction block."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.image_to_text = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout
        )
        self.text_to_image = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout
        )

        self.image_norm_q = nn.LayerNorm(dim)
        self.image_norm_ffn = nn.LayerNorm(dim)
        self.text_norm_q = nn.LayerNorm(dim)
        self.text_norm_ffn = nn.LayerNorm(dim)

        self.image_ffn = nn.Sequential(
            nn.Linear(dim, 2048), nn.GELU(), nn.Dropout(dropout), nn.Linear(2048, dim)
        )
        self.text_ffn = nn.Sequential(
            nn.Linear(dim, 2048), nn.GELU(), nn.Dropout(dropout), nn.Linear(2048, dim)
        )
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _add_pos(x: torch.Tensor, pos: torch.Tensor | None) -> torch.Tensor:
        return x if pos is None else x + pos

    def forward(
        self,
        text: torch.Tensor,
        image: torch.Tensor,
        image_pos: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # 1) Image queries text: I0(Q), T0(K/V) -> I1.
        image_q = self.image_norm_q(image)
        image_delta, image_to_text_weights = self.image_to_text(
            query=self._add_pos(image_q, image_pos),
            key=text,
            value=text,
        )
        image = image + self.dropout(image_delta)
        image = image + self.dropout(self.image_ffn(self.image_norm_ffn(image)))

        # 2) Text queries updated image: T0(Q), I1(K/V) -> T1.
        text_q = self.text_norm_q(text)
        text_delta, text_to_image_weights = self.text_to_image(
            query=text_q,
            key=self._add_pos(image, image_pos),
            value=image,
        )
        text = text + self.dropout(text_delta)
        text = text + self.dropout(self.text_ffn(self.text_norm_ffn(text)))

        return text, image, (image_to_text_weights, text_to_image_weights)


class TwoWayVoxTellModel(VoxTellModel):
    """Original VoxTell encoder/decoder with two cross-attentions per block."""

    def __init__(self, *args, bidirectional_layers: int = 6, **kwargs):
        super().__init__(*args, **kwargs)
        # The original one-way transformer is replaced only in this subclass.
        del self.transformer_decoder
        self.two_way_layers = nn.ModuleList([
            TwoWayCrossAttentionBlock(
                dim=self.query_dim,
                num_heads=self.TRANSFORMER_NUM_HEADS,
            )
            for _ in range(bidirectional_layers)
        ])

    def forward(self, img: torch.Tensor, text_embedding: torch.Tensor = None):
        if text_embedding is None:
            raise ValueError("TwoWayVoxTellModel requires text_embedding")

        # Keep the original VoxTell encoder and selected image memory path.
        skips = self.encoder(img)
        selected_feature = skips[self.selected_decoder_layer]

        image_tokens = rearrange(selected_feature, 'b c d h w -> b h w d c')
        image_tokens = self.project_bottleneck_embed(image_tokens)
        b, h, w, d, _ = image_tokens.shape
        image_tokens = rearrange(image_tokens, 'b h w d c -> (h w d) b c')

        text_tokens = text_embedding.squeeze(2)
        text_tokens = repeat(text_tokens, 'b n dim -> n b dim')
        text_tokens = self.project_text_embed(text_tokens)

        pos_embed = self._pos_enc_fn(
            torch.zeros(1, h, w, d, self.query_dim, device=selected_feature.device)
        )
        pos_embed = rearrange(pos_embed, 'b h w d c -> (h w d) b c')

        attention_maps = []
        for block in self.two_way_layers:
            text_tokens, image_tokens, weights = block(
                text_tokens, image_tokens, image_pos=pos_embed
            )
            attention_maps.append(weights)

        # The final updated text stream follows the original mask-embedding path.
        mask_embedding = repeat(text_tokens, 'n b dim -> b n dim')
        mask_embeddings = [
            projection(mask_embedding)
            for projection in self.project_to_decoder_channels
        ]

        outputs = []
        num_prompts = text_embedding.shape[1]
        for prompt_idx in range(num_prompts):
            prompt_embeds = [m[:, prompt_idx:prompt_idx + 1] for m in mask_embeddings]
            outputs.append(self.decoder(skips, prompt_embeds))

        outputs = [torch.cat(scale_outputs, dim=1) for scale_outputs in zip(*outputs)]
        return outputs if self.deep_supervision else outputs[0]
"""Two-way VoxTell with explicit T1/I1 concatenation fusion.

This is an isolated variant. It does not modify the original VoxTell model or
the previously added two-way trainer. After the two-way attention stack, the
updated text tokens are fused with a mean-pooled updated image representation
by concatenation and projection before mask-embedding generation.
"""

import torch
from torch import nn
from einops import rearrange, repeat



class CerviTextSegModel(TwoWayVoxTellModel):
    """Two-way VoxTell whose mask embedding uses explicit multimodal fusion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.multimodal_fusion = nn.Sequential(
            nn.Linear(2 * self.query_dim, self.query_dim),
            nn.GELU(),
            nn.LayerNorm(self.query_dim),
        )

    def forward(self, img: torch.Tensor, text_embedding: torch.Tensor = None):
        if text_embedding is None:
            raise ValueError("CerviTextSegModel requires text_embedding")

        skips = self.encoder(img)
        selected_feature = skips[self.selected_decoder_layer]

        image_tokens = rearrange(selected_feature, 'b c d h w -> b h w d c')
        image_tokens = self.project_bottleneck_embed(image_tokens)
        b, h, w, d, _ = image_tokens.shape
        image_tokens = rearrange(image_tokens, 'b h w d c -> (h w d) b c')

        text_tokens = text_embedding.squeeze(2)
        text_tokens = repeat(text_tokens, 'b n dim -> n b dim')
        text_tokens = self.project_text_embed(text_tokens)

        pos_embed = self._pos_enc_fn(
            torch.zeros(1, h, w, d, self.query_dim, device=selected_feature.device)
        )
        pos_embed = rearrange(pos_embed, 'b h w d c -> (h w d) b c')

        for block in self.two_way_layers:
            text_tokens, image_tokens, _ = block(
                text_tokens, image_tokens, image_pos=pos_embed
            )

        # T1: (N, B, C); I1: (N_img, B, C). Pool I1 so the two streams can be
        # concatenated without changing the original decoder interface.
        pooled_image_tokens = image_tokens.mean(dim=0, keepdim=True)
        pooled_image_tokens = pooled_image_tokens.expand(
            text_tokens.shape[0], -1, -1
        )
        fused_tokens = self.multimodal_fusion(
            torch.cat((text_tokens, pooled_image_tokens), dim=-1)
        )

        mask_embedding = repeat(fused_tokens, 'n b dim -> b n dim')
        mask_embeddings = [
            projection(mask_embedding)
            for projection in self.project_to_decoder_channels
        ]

        outputs = []
        num_prompts = text_embedding.shape[1]
        for prompt_idx in range(num_prompts):
            prompt_embeds = [m[:, prompt_idx:prompt_idx + 1] for m in mask_embeddings]
            outputs.append(self.decoder(skips, prompt_embeds))

        outputs = [torch.cat(scale_outs, dim=1) for scale_outs in zip(*outputs)]
        return outputs if self.deep_supervision else outputs[0]
