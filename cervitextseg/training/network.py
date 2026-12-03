"""nnU-Net wrapper and builder for CerviTextSeg."""

from typing import List, Tuple, Union
import importlib

import torch
import torch.nn as nn
from nnunetv2.utilities.network_initialization import InitWeights_He

from cervitextseg.model.cervitextseg_model import CerviTextSegModel


class CerviTextSegNNUNetWrapper(nn.Module):
    def __init__(
        self, input_channels: int, n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]], conv_op: type,
        kernel_sizes, strides, n_blocks_per_stage, n_conv_per_stage_decoder,
        conv_bias=False, norm_op=None, norm_op_kwargs=None, dropout_op=None,
        dropout_op_kwargs=None, nonlin=None, nonlin_kwargs=None,
        deep_supervision=False, num_maskformer_stages=5, query_dim=2048,
        decoder_layer=4, text_embedding_dim=2560, num_heads=8,
        project_to_decoder_hidden_dim=2048, use_decoder_self_attention=False,
        use_final_seg_layer=False, num_prompts=1, bidirectional_layers=6,
    ):
        super().__init__()
        self.num_prompts = num_prompts
        self.deep_supervision = deep_supervision
        self.voxtell = CerviTextSegModel(
            input_channels=input_channels, n_stages=n_stages,
            features_per_stage=features_per_stage, conv_op=conv_op,
            kernel_sizes=kernel_sizes, strides=strides,
            n_blocks_per_stage=n_blocks_per_stage,
            n_conv_per_stage_decoder=n_conv_per_stage_decoder,
            conv_bias=conv_bias, norm_op=norm_op, norm_op_kwargs=norm_op_kwargs,
            dropout_op=dropout_op, dropout_op_kwargs=dropout_op_kwargs,
            nonlin=nonlin, nonlin_kwargs=nonlin_kwargs,
            deep_supervision=deep_supervision,
            num_maskformer_stages=num_maskformer_stages, query_dim=query_dim,
            decoder_layer=decoder_layer, text_embedding_dim=text_embedding_dim,
            num_heads=num_heads,
            project_to_decoder_hidden_dim=project_to_decoder_hidden_dim,
            use_decoder_self_attention=use_decoder_self_attention,
            use_final_seg_layer=use_final_seg_layer,
            bidirectional_layers=bidirectional_layers,
        )
        self.register_buffer(
            'dummy_text_embedding', torch.zeros(1, num_prompts, 1, text_embedding_dim)
        )

    def forward(self, x, text_embedding=None):
        if text_embedding is None:
            b = x.shape[0]
            text_embedding = self.dummy_text_embedding.expand(b, -1, -1, -1)
            text_embedding = text_embedding.to(device=x.device, dtype=x.dtype)
        return self.voxtell(x, text_embedding)

    @property
    def decoder(self):
        return self.voxtell.decoder

    @property
    def encoder(self):
        return self.voxtell.encoder

    def forward_with_text_prompts(self, x, text_embeddings):
        return self.voxtell(x, text_embeddings)

    def initialize(self):
        InitWeights_He(1e-2)(self)
        if hasattr(self.voxtell, 'initialize'):
            self.voxtell.initialize()


def build_cervitextseg_network(
    input_channels, num_output_channels, plans, dataset_json,
    configuration='3d_fullres', deep_supervision=False, voxtell_overrides=None,
):
    config = plans['configurations'][configuration]
    raw = dict(config['architecture']['arch_kwargs'])

    def resolve(path):
        if path is None or not isinstance(path, str):
            return path
        module, name = path.rsplit('.', 1)
        return getattr(importlib.import_module(module), name)

    for key in config['architecture'].get('_kw_requires_import', []):
        raw[key] = resolve(raw.get(key))

    kwargs = {
        'n_stages': raw['n_stages'], 'features_per_stage': raw['features_per_stage'],
        'conv_op': raw['conv_op'], 'kernel_sizes': raw['kernel_sizes'],
        'strides': raw['strides'],
        'n_blocks_per_stage': raw.get('n_blocks_per_stage', raw.get('n_conv_per_stage')),
        'n_conv_per_stage_decoder': raw['n_conv_per_stage_decoder'],
        'conv_bias': raw.get('conv_bias', False), 'norm_op': raw.get('norm_op'),
        'norm_op_kwargs': raw.get('norm_op_kwargs'), 'dropout_op': raw.get('dropout_op'),
        'dropout_op_kwargs': raw.get('dropout_op_kwargs'), 'nonlin': raw.get('nonlin'),
        'nonlin_kwargs': raw.get('nonlin_kwargs'),
    }
    overrides = {
        'num_maskformer_stages': 5, 'query_dim': 2048,
        'decoder_layer': 4, 'text_embedding_dim': 2560, 'num_heads': 8,
        'project_to_decoder_hidden_dim': 2048, 'num_prompts': 1,
        'bidirectional_layers': 6,
    }
    overrides.update(voxtell_overrides or {})
    kwargs.update(overrides)
    return CerviTextSegNNUNetWrapper(
        input_channels=input_channels, deep_supervision=deep_supervision, **kwargs
    )
