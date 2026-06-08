# ------------------------------------------------------------------------
# Modified from TE-TAD
# Copyright (c) 2024. Ho-Joong Kim.
# ------------------------------------------------------------------------
# Modified from TadTR: End-to-end Temporal Action Detection with Transformer
# Copyright (c) 2021. Xiaolong Liu.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
# and DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from .ops.temporal_deform_attn import DeformAttn
from .modules import ResizerBackbone, GatedConv
from .utils import get_feature_grids
from .utils import MLP, _get_activation_fn

from .BiMamba2_1D import BiMamba2_1D


class DeformableTransformer(nn.Module):
    def __init__(self, d_model=256, n_heads=8, n_deform_heads=2, gc_kernel_size=11, dc_level=2, group_conv=True, base_scale=2.0, max_queries=3000,
                 num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=1024, enc_dropout=0.1, dec_dropout=0.0, attn_dropout=0.1,
                 activation="relu", return_intermediate_dec=False, fix_encoder_proposals=True,
                 num_feature_levels=4, num_sampling_levels=4, dec_n_points=4, length_ratio=-1,
                 temperature=10000, num_classes=20, query_selection_ratio=0.5,
                 pre_mamba_layers=0
                 
                 ):
        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_deform_heads = n_deform_heads
        self.base_scale = base_scale
        self.max_queries = max_queries
        self.num_sampling_levels = num_sampling_levels
        self.fix_encoder_proposals = fix_encoder_proposals
        self.length_ratio = length_ratio
        self.query_selection_ratio = query_selection_ratio
        self.pre_mamba_layers = pre_mamba_layers
        print(f"pre_mamba_layers: {pre_mamba_layers}")

        # self.pre_mambas = nn.ModuleList([
        #     TemporalMambaPreEncoder(
        #         d_model=d_model,
        #         dropout=enc_dropout,
        #         d_state=16,
        #         d_conv=4,
        #         expand=2,
        #     )
        #     for _ in range(self.pre_mamba_layers)
        # ])
        self.pre_mambas = nn.ModuleList([
            TemporalBiMamba2PreEncoder(
                d_model=d_model,
                dropout=enc_dropout,
                # init_alpha=0.1,
                mamba2_args=dict(
                    n_layer=1,        # 关键：pre-encoder 只用 1 层
                    d_state=64,
                    d_conv=4,
                    expand=2,
                    headdim=64,
                    chunk_size=64,
                ),
            )
            for _ in range(self.pre_mamba_layers)
        ])

        encoder_layer = DeformableTransformerEncoderLayer(
            d_model, dim_feedforward, gc_kernel_size, dc_level, enc_dropout, group_conv
        )
        self.encoder = DeformableTransformerEncoder(encoder_layer, num_encoder_layers)

        decoder_layer = DeformableTransformerDecoderLayer(
            d_model, dim_feedforward, dec_dropout, attn_dropout, activation,
            num_sampling_levels, n_heads, n_deform_heads, dec_n_points
        )

        self.decoder = DeformableTransformerDecoder(
            decoder_layer, num_decoder_layers,
            d_model=d_model, return_intermediate=return_intermediate_dec,
            temperature=temperature
        )

        self.level_embed = nn.Embedding(num_feature_levels, d_model)
        self.num_feature_levels = num_feature_levels
        self.enc_proj = ResizerBackbone(d_model, d_model, kernel_size=3, num_feature_levels=num_feature_levels, scale_factor=0.5, with_ln=True)
        self.num_classes = num_classes
        self.one_to_many_cls = nn.Linear(d_model, num_classes)

        self.encoder_out = nn.Linear(d_model, d_model)
        self.encoder_out_norm = nn.LayerNorm(d_model)

        self.content_proj = nn.Linear(d_model, d_model)
        self.content_norm = nn.LayerNorm(d_model)
        scales = [2 ** lvl for lvl in range(num_feature_levels)]
        self.learnable_scale = nn.Parameter(torch.tensor(scales, dtype=torch.float32))

        self.memory_proj = nn.Linear(d_model, d_model)
        self.memory_norm = nn.LayerNorm(d_model)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, DeformAttn):
                m._reset_parameters()

    def get_proposal_pos_embed(self, proposals):
        temperature = 10000
        dim_t = torch.arange(self.d_model, dtype=torch.float32, device=proposals.device)
        dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode='trunc') / self.d_model)
        # N, L, 4, 128
        pos_ct = proposals[:, :, [0]] / dim_t
        pos_w = proposals[:, :, [1]] / dim_t
        pos_ct = torch.stack((pos_ct[:, :, 0::2].sin(), pos_ct[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_ct, pos_w), dim=2)
        # N, L, 4, 64, 2
        return pos

    def get_valid_ratio(self, mask):
        _, T = mask.shape
        valid_T = torch.sum(~mask, 1)
        valid_ratio = valid_T.float() / T
        return valid_ratio    # shape=(bs)

    def gen_encoder_output_proposals(self, memory, memory_padding_mask, temporal_lengths, grids, fps, stride):
        N_, S_, C_ = memory.shape
        proposals = []
        _cur = 0

        base_scale = self.base_scale / fps
        for lvl, T_ in enumerate(temporal_lengths):
            timeline = grids[:, _cur:(_cur + T_)]

            scale = torch.ones_like(timeline) * (base_scale[..., None]) * 2 ** lvl
            proposal = torch.stack((timeline, scale), -1).view(N_, -1, 2)
            proposals.append(proposal)
            _cur += T_

        output_proposals = torch.cat(proposals, dim=1)
        output_proposals_valid = ~memory_padding_mask
        output_proposals = torch.cat([
            output_proposals[..., :1],
            output_proposals[..., 1:].log()
        ], dim=-1)

        output_memory = memory
        output_memory = output_memory.masked_fill(memory_padding_mask[..., None], float(0))
        output_memory = self.encoder_out_norm(self.encoder_out(output_memory))

        return output_memory, output_proposals, output_proposals_valid


    def forward(self, srcs, masks, pos_embeds, grids,
                feature_durations, fps, stride, query_embed=None):
        '''
        Params:
            srcs: list of Tensor with shape (bs, c, t)
            masks: list of Tensor with shape (bs, t)
            pos_embeds: list of Tensor with shape (bs, c, t)
            query_embed: list of Tensor with shape (nq, 2c)
        Returns:
            hs: list, per layer output of decoder
            init_reference_out: reference points predicted from query embeddings
            inter_references_out: reference points predicted from each decoder layer
            memory: (bs, c, t), final output of the encoder
        '''

        # === Pre-Mamba global temporal modeling ===
        x = srcs[0].transpose(1, 2)   # (bs, T, C)
        if self.pre_mamba_layers > 0:
            for layer in self.pre_mambas:
                x = layer(x, masks[0])
        # === Original DiGIT encoder (unchanged) ===
        memory = self.encoder(x, masks[0])
        # deformable encoder
        # memory = self.encoder(srcs[0].transpose(1, 2), masks[0])  # shape=(bs, t, c)
        enc_input = memory.transpose(1, 2)
        srcs, masks = self.enc_proj(enc_input, masks[0])

        cur_stride = stride
        if self.num_feature_levels > 1:
            for l in range(1, self.num_feature_levels):
                mask = masks[l]
                cur_stride = stride * 2 ** l
                grid = get_feature_grids(mask, fps, cur_stride, cur_stride)
                for i, (g, m, m2) in enumerate(zip(grids[-1], mask, masks[l-1])):
                    g = F.interpolate(g[None, None, ~m2], size=(~m).sum().item(), mode='linear')[0, 0, :]
                    grid[i, :g.size(0)] = g

                grids.append(grid)

        # prepare input for encoder
        src_flatten = []
        mask_flatten = []
        grid_flatten = []
        temporal_lengths = []
        for lvl, (src, mask, grid) in enumerate(zip(srcs, masks, grids)):
            bs, c, t = src.shape
            temporal_lengths.append(t)
            # (bs, c, t) => (bs, t, c)
            src = src.transpose(1, 2) + self.level_embed.weight[lvl].view(1, 1, -1)
            src_flatten.append(src)
            mask_flatten.append(mask)
            grid_flatten.append(grid)
        src_flatten = torch.cat(src_flatten, dim=1)
        mask_flatten = torch.cat(mask_flatten, dim=1)
        grid_flatten = torch.cat(grid_flatten, dim=1)
        temporal_lengths = torch.as_tensor(temporal_lengths, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat((temporal_lengths.new_zeros((1, )), temporal_lengths.cumsum(0)[:-1]), dim=0)
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], dim=1)   # (bs, nlevels)

        bs, t, c = memory.shape

        output_memory, output_proposals, output_proposals_valid = self.gen_encoder_output_proposals(
            src_flatten, mask_flatten, temporal_lengths, grid_flatten.detach(), fps, stride
        )
        memory_input = self.memory_norm(self.memory_proj(src_flatten))

        enc_outputs_class = self.decoder.class_embed[-1](output_memory)
        enc_outputs_mask = ~output_proposals_valid
        enc_scores = enc_outputs_class.squeeze(-1)

        valid_scores = enc_scores.masked_fill(enc_outputs_mask, float('-50000'))

        enc_outputs_segment = output_proposals
        if self.fix_encoder_proposals:
            enc_outputs_segment_updated = enc_outputs_segment
        else:
            enc_outputs_segment_updated = self.decoder.segment_embed[-1](output_memory)
            enc_outputs_segment_updated = torch.cat([
                output_proposals[..., :1] + enc_outputs_segment_updated[..., :1] * (output_proposals[..., 1:].exp().sum(dim=-1, keepdim=True).detach()),
                output_proposals[..., 1:] + enc_outputs_segment_updated[..., 1:], 
            ], dim=-1)

        # Top-k selection
        ratio = self.query_selection_ratio
        num_valid_points = (valid_scores > float('-50000')).sum(dim=1)
        num_queries = (num_valid_points * ratio).int()
        num_queries = torch.clamp(num_queries, max=self.max_queries)

        max_num_queries = num_queries.max().item()
        query_mask = torch.ones(bs, max_num_queries, dtype=torch.bool, device=valid_scores.device)
        topk_segments = torch.zeros(bs, max_num_queries, 2, device=enc_outputs_segment.device)
        topk_segments_updated = torch.zeros(bs, max_num_queries, 2, device=enc_outputs_segment.device)
        topk_valid_scores = torch.zeros(bs, max_num_queries, device=valid_scores.device)
        topk_content = torch.zeros(bs, max_num_queries, src_flatten.size(-1), device=valid_scores.device, dtype=torch.float32)
        for i, num_point in enumerate(num_queries):
            cur_valid_score, cur_topk_indices = torch.topk(valid_scores[i], num_point, dim=0)
            topk_valid_scores[i, :num_point] = cur_valid_score
            topk_segments[i, :num_point] = torch.gather(enc_outputs_segment[i], 0, cur_topk_indices.unsqueeze(-1).expand(-1, 2))
            topk_segments_updated[i, :num_point] = torch.gather(enc_outputs_segment_updated[i], 0, cur_topk_indices.unsqueeze(-1).expand(-1, 2))
            # topk_enc_classes[i, :num_point] = torch.gather(enc_classes[i], 0, cur_topk_indices)
            query_mask[i, :num_point] = False
            topk_content[i, :num_point] = torch.gather(src_flatten[i], 0, cur_topk_indices.unsqueeze(-1).expand(-1, src_flatten.size(-1)))
        input_mask = query_mask

        tgt = self.content_norm(self.content_proj(topk_content.detach()))

        hs, inter_grids = self.decoder(
            tgt, topk_segments, feature_durations, fps,
            memory_input, temporal_lengths, level_start_index,
            valid_ratios, mask_flatten, query_embed, input_mask,
            None,
        )

        return (
            hs, inter_grids,
            enc_outputs_class, enc_outputs_segment_updated, enc_outputs_mask, output_proposals, query_mask
        )


class DeformableTransformerEncoderLayer(nn.Module):
    def __init__(self,d_model=256, d_ffn=1024, gc_kernel_size=11, dc_level=2, dropout=0.1, group_conv=True):
        super().__init__()

        if dc_level == 3:
            self.self_attn = GatedConv(d_model, kernel_size=gc_kernel_size, num_levels=dc_level, hidden_dim=2049, group_conv=group_conv)
        else:
            self.self_attn = GatedConv(d_model, kernel_size=gc_kernel_size, num_levels=dc_level, hidden_dim=d_ffn, group_conv=group_conv)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, src):
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout3(src2))
        return src

    def forward(self, src, mask):
        src2 = self.self_attn(src, mask)
        src = self.norm1(src + self.dropout1(src2))
        return src


class DeformableTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, src, mask):
        '''
        src: shape=(bs, t, c)
        temporal_lens: shape=(n_levels). content: [t1, t2, t3, ...]
        level_start_index: shape=(n_levels,). [0, t1, t1+t2, ...]
        valid_ratios: shape=(bs, n_levels).
        '''
        output = src
        for _, layer in enumerate(self.layers):
            output = layer(output, mask)
        return output


class DeformableTransformerDecoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024,
                 dropout=0.1, attn_dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_deform_heads=8, n_points=4, pre_norm=True):
        super().__init__()

        # cross attention
        self.cross_attn = DeformAttn(d_model, n_levels, n_deform_heads, n_points, dropout=attn_dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # # # boundary-aware cross attention
        self.cross_attn_se = DeformAttn(d_model, n_levels, n_deform_heads, n_points, dropout=attn_dropout, boundary_aware=True)
        self.dropout_se = nn.Dropout(dropout)
        self.norm_se = nn.LayerNorm(d_model)

        # self attention 
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=attn_dropout, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

        self.pre_norm = pre_norm
        

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = self.norm3(tgt + self.dropout4(tgt2))
        return tgt

    def forward(self, tgt, query_pos, reference_points, src, temporal_lengths, level_start_index, src_padding_mask=None, query_mask=None, attn_mask=None, iou_bias=None):
        # self attention
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(
            q, k, tgt,
            key_padding_mask=query_mask, attn_mask=attn_mask,
            need_weights=False
        )[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))

        # cross attention
        tgt2, _ = self.cross_attn(
            self.with_pos_embed(tgt, query_pos), reference_points, src,
            temporal_lengths, level_start_index, src_padding_mask
        )
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        
        # # # cross attention_boundary
        tgt2, _ = self.cross_attn_se(
            self.with_pos_embed(tgt, query_pos), reference_points, src,
            temporal_lengths, level_start_index, src_padding_mask
        )
        tgt = tgt + self.dropout_se(tgt2)
        tgt = self.norm_se(tgt)
        tgt = self.forward_ffn(tgt)

        return tgt

class DeformableTransformerDecoder(nn.Module):
    def __init__(
        self, decoder_layer, num_layers, d_model=256, return_intermediate=False, temperature=10000
    ):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate
        # hack implementation for iterative bounding box refinement and two-stage Deformable DETR
        self.segment_embed = None
        self.class_embed = None
        self.d_model = d_model
        self.grid_head = MLP(d_model * 2, d_model, d_model, 2)
        self.temperature = temperature

    def get_proposal_pos_embed(self, proposals):
        scale = 2 * math.pi

        dim_t = torch.arange(self.d_model, dtype=torch.float32, device=proposals.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode='trunc') / self.d_model)
        # N, L, 4
        proposals = proposals * scale
        # N, L, 4, 128
        pos_ct = proposals[:, :, [0]] / dim_t
        pos_w = proposals[:, :, [1]] / dim_t
        pos_ct = torch.stack((pos_ct[:, :, 0::2].sin(), pos_ct[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_ct, pos_w), dim=2)

        # N, L, 4, 64, 2
        return pos

    def forward(self, tgt, enc_output_segments, feature_durations, fps,
                src, temporal_lens, src_level_start_index, src_valid_ratios,
                src_padding_mask=None, query_pos=None, query_mask=None, attn_mask=None):
        '''
        tgt: [bs, nq, C]
        reference_points: [bs, nq, 1 or 2]
        src: [bs, T, C]
        src_valid_ratios: [bs, levels]
        '''
        output = tgt
        intermediate = []
        intermediate_grids = []
        segment_outputs = enc_output_segments.detach()

        reference_points = torch.cat([
            segment_outputs[..., :1], segment_outputs[..., 1:].exp()
        ], dim=-1)
        for lid, layer in enumerate(self.layers):
            reference_points_input = reference_points / feature_durations[:, None, None]
            reference_points_input = reference_points_input[:, :, None, :] * src_valid_ratios[:, None, :, None]
            iou_bias = None

            grid_sine_embed = self.get_proposal_pos_embed(reference_points)
            raw_query_pos = self.grid_head(grid_sine_embed) # nq, bs, 256
            query_pos = raw_query_pos

            output = layer(output, query_pos, reference_points_input, src, temporal_lens, src_level_start_index, src_padding_mask, query_mask, attn_mask, iou_bias)

            # segment refinement
            if self.segment_embed is not None:
                segment_outputs_detach = segment_outputs.detach()
                segment_outputs = self.segment_embed[lid](output)
                segment_outputs = torch.cat([
                    segment_outputs_detach[..., :1] + segment_outputs[..., :1] * (segment_outputs_detach[..., 1:].exp().sum(dim=-1, keepdim=True).detach()),
                    segment_outputs_detach[..., 1:] + segment_outputs[..., 1:],
                ], dim=-1)

                new_reference_points = torch.cat([
                    segment_outputs[..., :1], segment_outputs[..., 1:].exp()
                ], dim=-1)
                reference_points = new_reference_points.detach()

            if self.return_intermediate:
                intermediate.append(output)
                intermediate_grids.append(segment_outputs)

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(intermediate_grids)

        return output, segment_outputs
    
class TemporalMambaPreEncoder(nn.Module):
    def __init__(
        self,
        d_model,
        dropout=0.1,
        d_state=16,
        d_conv=4,
        expand=2,
    ):
        super().__init__()
        from mamba_ssm import Mamba

        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src, mask=None):
        # src: (bs, T, C)
        out = self.mamba(src)
        if mask is not None:
            out = out.masked_fill(mask.unsqueeze(-1), 0.0)
        return self.norm(src + self.dropout(out))


class TemporalBiMamba2PreEncoder(nn.Module):
    """
    Plug-and-play BiMamba2 pre-encoder for DiGIT.
    Design goals:
        - Global bidirectional temporal modeling
        - Identity-biased residual
        - Minimal interference with DiGIT encoder
    """
    def __init__(
        self,
        d_model,
        dropout=0.1,
        init_alpha=0.1,
        mamba2_args=None,
    ):
        super().__init__()

        if mamba2_args is None:
            mamba2_args = {}

        # BiMamba2_1D expects (B, C, T)
        self.bimamba = BiMamba2_1D(
            cin=d_model,
            cout=d_model,
            d_model=d_model,
            **mamba2_args,
        )

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # identity-biased residual strength
        # self.alpha = nn.Parameter(torch.tensor(init_alpha))

    def forward(self, src, mask=None):
        """
        src: (bs, T, C)
        mask: (bs, T)
        """
        residual = src
        # (bs, T, C) -> (bs, C, T)
        x = src.transpose(1, 2)
        x = self.bimamba(x)
        # (bs, C, T) -> (bs, T, C)
        x = x.transpose(1, 2)
        if mask is not None:
            x = x.masked_fill(mask.unsqueeze(-1), 0.0)
        x = self.dropout(x)
        # identity-biased residual
        out = residual + x
        # alpha = torch.clamp(self.alpha, 0, 1)
        # out = residual + self.alpha * x
        out = self.norm(out)
        return out


class MambaEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        dropout=0.1,
        d_state=16,
        d_conv=4,
        expand=2,
    ):
        super().__init__()
        from mamba_ssm import Mamba

        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src, mask=None):
        # src: (bs, T, C)
        out = self.mamba(src)
        src = self.norm(src + self.dropout(out))
        return src

class BiMamba2EncoderLayer(nn.Module):
    """
    Mamba-only encoder layer using bidirectional Mamba2 (BiMamba2_1D).
    Mirrors the design of MambaEncoderLayer but replaces the unidirectional
    `mamba_ssm.Mamba` with the custom BiMamba2_1D module:
        src ──► BiMamba2 ──► dropout ──► + src ──► LayerNorm
    BiMamba2_1D expects (B, C, T); we transpose around the call.
    The forward pass also zero-pads invalid positions before/after the SSM,
    matching the practice in GatedConvBiMamba2EncoderLayer.
    """
    def __init__(
        self,
        d_model,
        dropout=0.1,
        bimamba_args=None,
    ):
        super().__init__()

        if bimamba_args is None:
            bimamba_args = dict(
                n_layer=1,
                d_state=64,
                d_conv=4,
                expand=2,
                headdim=64,
                chunk_size=64,
            )

        self.bimamba = BiMamba2_1D(
            cin=d_model,
            cout=d_model,
            d_model=d_model,
            **bimamba_args,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    @staticmethod
    def _zero_pad(x, mask):
        if mask is None:
            return x
        return x.masked_fill(mask.unsqueeze(-1), 0.0)

    def forward(self, src, mask=None):
        # src: (bs, T, C)
        x = self._zero_pad(src, mask)
        x = x.transpose(1, 2)          # (B, C, T)
        x = self.bimamba(x)
        x = x.transpose(1, 2)          # (B, T, C)
        x = self._zero_pad(x, mask)
        out = self.norm(src + self.dropout(x))
        return out


class GatedConvMambaEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        d_ffn=1024,
        gc_kernel_size=11,
        dc_level=2,
        dropout=0.1,
        group_conv=True,
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
    ):
        super().__init__()
        from mamba_ssm import Mamba

        # === 原 DiGIT GatedConv（完全复用）===
        self.gated_conv = GatedConv(
            d_model,
            kernel_size=gc_kernel_size,
            num_levels=dc_level,
            hidden_dim=d_ffn,
            group_conv=group_conv,
        )

        # === Mamba 全局建模 ===
        self.mamba = Mamba(
            d_model=d_model,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
        )

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src, mask):
        """
        src: (bs, T, C)
        mask: (bs, T)
        """
        # 1) 多尺度边界感知（DiGIT 原生）
        src2 = self.gated_conv(src, mask)

        # 2) 全局状态建模（Mamba）
        src3 = self.mamba(src2)

        # 3) Residual
        out = src + self.dropout(src3)
        out = self.norm(out)
        return out

class MultiScaleMambaEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        d_ffn,
        gc_kernel_size=11,
        dc_level=2,
        dropout=0.1,
        group_conv=True,
        d_state=16,
        d_conv=4,
        expand=2,
    ):
        super().__init__()
        from mamba_ssm import Mamba

        # ---------- Multi-scale Mamba ----------
        self.mamba_1 = Mamba(d_model, d_state, d_conv, expand)  # η=1
        self.mamba_2a = Mamba(d_model, d_state, d_conv, expand) # η=2 even
        self.mamba_2b = Mamba(d_model, d_state, d_conv, expand) # η=2 odd
        self.mamba_3a = Mamba(d_model, d_state, d_conv, expand) # η=3 mod0
        self.mamba_3b = Mamba(d_model, d_state, d_conv, expand)
        self.mamba_3c = Mamba(d_model, d_state, d_conv, expand)

        # ---------- Scale alignment ----------
        self.scale_proj1 = nn.Linear(d_model, d_model)
        self.scale_proj2 = nn.Linear(d_model, d_model)
        self.scale_proj3 = nn.Linear(d_model, d_model)

        # ---------- DiGIT local gated conv ----------
        self.gated_conv = GatedConv(
            d_model,
            kernel_size=gc_kernel_size,
            num_levels=dc_level,
            hidden_dim=d_ffn,
            group_conv=group_conv
        )

        # ---------- Learnable fusion ----------
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src, mask=None):
        B, T, C = src.shape

        # ===== η=1 =====
        x1 = self.mamba_1(src)

        # ===== η=2 =====
        x_even = src[:, ::2]
        x_odd  = src[:, 1::2]
        x2e = self.mamba_2a(x_even)
        x2o = self.mamba_2b(x_odd)

        x2 = torch.zeros_like(src)
        x2[:, ::2] = x2e
        x2[:, 1::2] = x2o

        # ===== η=3 =====
        pad = (3 - T % 3) % 3
        if pad > 0:
            src_pad = F.pad(src, (0, 0, 0, pad))
        else:
            src_pad = src

        xg0 = src_pad[:, ::3]
        xg1 = src_pad[:, 1::3]
        xg2 = src_pad[:, 2::3]

        y0 = self.mamba_3a(xg0)
        y1 = self.mamba_3b(xg1)
        y2 = self.mamba_3c(xg2)

        x3 = torch.zeros_like(src_pad)
        x3[:, ::3] = y0
        x3[:, 1::3] = y1
        x3[:, 2::3] = y2
        x3 = x3[:, :T]

        # ===== Scale alignment + fusion =====
        x1 = self.norm(self.scale_proj1(x1))
        x2 = self.norm(self.scale_proj2(x2))
        x3 = self.norm(self.scale_proj3(x3))

        x_mamba = x1 + x2 + x3

        if mask is not None:
            x_mamba = x_mamba.masked_fill(mask.unsqueeze(-1), 0.0)

        # gated fusion
        gated_out = self.gated_conv(x_mamba, mask)
        src = self.norm(src + self.dropout(gated_out))
        return src

class GatedConvBiMamba2EncoderLayer(nn.Module):
    """
    Encoder layer combining DiGIT GatedConv (local, multi-scale, boundary-aware)
    and BiMamba2 (global, bidirectional SSM).

    `bimamba_position` switches the two branches' order for A/B comparison:
        "L2G"  : GatedConv -> BiMamba2   (local then global)  [recommended]
        "G2L"   : BiMamba2   -> GatedConv (global then local)
    """
    def __init__(
        self,
        d_model,
        d_ffn=1024,
        gc_kernel_size=11,
        dc_level=2,
        dropout=0.1,
        group_conv=True,
        bimamba_args=None,
        bimamba_position="G2L",
    ):
        super().__init__()

        assert bimamba_position in ("G2L", "L2G"), \
            f"bimamba_position must be 'G2L' or 'L2G', got {bimamba_position}"
        self.bimamba_position = bimamba_position
        print(f"BiMamba2 position in encoder layer: {self.bimamba_position}")

        if bimamba_args is None:
            bimamba_args = dict(
                n_layer=1,
                d_state=64,
                d_conv=4,
                expand=2,
                headdim=64,
                chunk_size=64,
            )

        if dc_level == 3:
            self.gated_conv = GatedConv(d_model, kernel_size=gc_kernel_size, num_levels=dc_level, hidden_dim=2049, group_conv=group_conv)
        else:
            self.gated_conv = GatedConv(d_model, kernel_size=gc_kernel_size, num_levels=dc_level, hidden_dim=d_ffn, group_conv=group_conv)

        self.bimamba = BiMamba2_1D(
            cin=d_model,
            cout=d_model,
            d_model=d_model,
            **bimamba_args,
        )

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _zero_pad(x, mask):
        # x: (B, T, C); mask: (B, T) True = padding
        if mask is None:
            return x
        return x.masked_fill(mask.unsqueeze(-1), 0.0)

    def _run_bimamba(self, x, mask):
        # BiMamba2 is a recursive SSM and does not accept a mask;
        # its backward pass would otherwise propagate padding into valid tokens.
        # Zero-out padding BEFORE the SSM and again AFTER to keep the output clean.
        x = self._zero_pad(x, mask)
        x = x.transpose(1, 2)   # (B, C, T)
        x = self.bimamba(x)
        x = x.transpose(1, 2)   # (B, T, C)
        x = self._zero_pad(x, mask)
        return x

    def forward_L2G(self, src, mask):
        """Local -> Global:  GatedConv -> BiMamba2 (recommended)."""
        residual = src
        x = self.gated_conv(src, mask)     # local; internally masks pre/post conv
        x = self._run_bimamba(x, mask)     # global; recursive SSM, mask-guarded
        out = self.norm(residual + self.dropout(x))
        return out

    def forward_G2L(self, src, mask):
        """Global -> Local:  BiMamba2 -> GatedConv."""
        residual = src
        x = self._run_bimamba(src, mask)   # global first
        x = self.gated_conv(x, mask)       # local
        out = self.norm(residual + self.dropout(x))
        return out

    def forward(self, src, mask):
        if self.bimamba_position == "G2L":
            return self.forward_G2L(src, mask)
        return self.forward_L2G(src, mask)


class GatedConvBiMamba2ParallelEncoderLayer(nn.Module):
    """
    Parallel Fusion: GatedConv and BiMamba2 run independently on the same input,
    their outputs are summed and added back to the residual via a single norm.

    src ──┬── GatedConv ──┐
          │               ├── sum ── dropout ── + src ── LayerNorm
          └── BiMamba2 ───┘

    Compared to the serial (G2L / L2G) version, the two branches do NOT share
    a gradient path through each other, which tends to make training more stable
    and lets each branch specialise independently (local vs. global).
    """
    def __init__(
        self,
        d_model,
        d_ffn=1024,
        gc_kernel_size=11,
        dc_level=2,
        dropout=0.1,
        group_conv=True,
        bimamba_args=None,
    ):
        super().__init__()

        if bimamba_args is None:
            bimamba_args = dict(
                n_layer=1,
                d_state=64,
                d_conv=4,
                expand=2,
                headdim=64,
                chunk_size=64,
            )

        if dc_level == 3:
            self.gated_conv = GatedConv(d_model, kernel_size=gc_kernel_size, num_levels=dc_level, hidden_dim=2049, group_conv=group_conv)
        else:
            self.gated_conv = GatedConv(d_model, kernel_size=gc_kernel_size, num_levels=dc_level, hidden_dim=d_ffn, group_conv=group_conv)

        self.bimamba = BiMamba2_1D(
            cin=d_model,
            cout=d_model,
            d_model=d_model,
            **bimamba_args,
        )

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _zero_pad(x, mask):
        if mask is None:
            return x
        return x.masked_fill(mask.unsqueeze(-1), 0.0)

    def _run_bimamba(self, x, mask):
        x = self._zero_pad(x, mask)
        x = x.transpose(1, 2)   # (B, C, T)
        x = self.bimamba(x)
        x = x.transpose(1, 2)   # (B, T, C)
        x = self._zero_pad(x, mask)
        return x

    def forward(self, src, mask):
        local_out = self.gated_conv(src, mask)       # (B, T, C)  局部多尺度
        global_out = self._run_bimamba(src, mask)    # (B, T, C)  全局双向
        out = self.norm(src + self.dropout(local_out + global_out))
        return out


class MambaEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        print(f"{num_layers}层Mamba-based encoder")
        self.layers = _get_clones(encoder_layer, num_layers)

    def forward(self, src, mask):
        output = src
        for layer in self.layers:
            output = layer(output, mask)
        return output

class MambaDeformableTransformer(DeformableTransformer):
    def __init__(self, *args,
                 mamba_d_state=16,
                 mamba_d_conv=4,
                 mamba_expand=2,
                 **kwargs):
        super().__init__(*args, **kwargs)

        # 用 Mamba Encoder 替换原 Encoder
        # 纯 Mamba Encoder
        mamba_layer = MambaEncoderLayer(
            d_model=self.d_model,
            dropout=kwargs.get("enc_dropout", 0.1),
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
        )
        self.encoder = MambaEncoder(
            mamba_layer,
            num_layers=kwargs.get("num_encoder_layers", 6),
        )

class GatedConvMambaDeformableTransformer(DeformableTransformer):
    def __init__(self, *args,
                 mamba_d_state=16,
                 mamba_d_conv=4,
                 mamba_expand=2,
                 **kwargs):
        super().__init__(*args, **kwargs)

        # 用 Mamba Encoder 替换原 Encoder
        # === Hybrid Mamba + Gated Conv Encoder ===
        mamba_layer = GatedConvMambaEncoderLayer(
            d_model=self.d_model,
            d_ffn=kwargs.get("dim_feedforward", 1024),
            gc_kernel_size=kwargs.get("gc_kernel_size", 11),
            dc_level=kwargs.get("dc_level", 2),
            dropout=kwargs.get("enc_dropout", 0.1),
            group_conv=kwargs.get("group_conv", True),
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
        )

        self.encoder = MambaEncoder(
            mamba_layer,
            num_layers=kwargs.get("num_encoder_layers", 6),
        )

class GatedConvMSMambaDeformableTransformer(DeformableTransformer):
    def __init__(self, *args,
                 mamba_d_state=16,
                 mamba_d_conv=4,
                 mamba_expand=2,
                 **kwargs):
        super().__init__(*args, **kwargs)

        mamba_layer = MultiScaleMambaEncoderLayer(
            d_model=self.d_model,
            d_ffn=kwargs["dim_feedforward"],
            gc_kernel_size=kwargs["gc_kernel_size"],
            dc_level=kwargs["dc_level"],
            dropout=kwargs["enc_dropout"],
            group_conv=kwargs["group_conv"],
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
        )

        self.encoder = MambaEncoder(
            mamba_layer,
            num_layers=kwargs.get("num_encoder_layers", 6),
        )


class BiMamba2DeformableTransformer(DeformableTransformer):
    """
    Mamba-only encoder ablation using bidirectional Mamba2 (BiMamba2_1D).
    Mirrors MambaDeformableTransformer but swaps in BiMamba2EncoderLayer.
    """
    def __init__(self, *args,
                 bimamba_n_layer=1,
                 bimamba_d_state=64,
                 bimamba_d_conv=4,
                 bimamba_expand=2,
                 bimamba_headdim=64,
                 bimamba_chunk_size=64,
                 **kwargs):
        super().__init__(*args, **kwargs)

        encoder_layer = BiMamba2EncoderLayer(
            d_model=self.d_model,
            dropout=kwargs.get("enc_dropout", 0.1),
            bimamba_args=dict(
                n_layer=bimamba_n_layer,
                d_state=bimamba_d_state,
                d_conv=bimamba_d_conv,
                expand=bimamba_expand,
                headdim=bimamba_headdim,
                chunk_size=bimamba_chunk_size,
            ),
        )
        self.encoder = MambaEncoder(
            encoder_layer,
            num_layers=kwargs.get("num_encoder_layers", 6),
        )


class GatedConvBiMamba2DeformableTransformer(DeformableTransformer):
    def __init__(self, *args, bimamba_position="G2L", **kwargs):
        super().__init__(*args, **kwargs)

        encoder_layer = GatedConvBiMamba2EncoderLayer(
            d_model=self.d_model,
            d_ffn=kwargs.get("dim_feedforward", 1024),
            gc_kernel_size=kwargs.get("gc_kernel_size", 11),
            dc_level=kwargs.get("dc_level", 2),
            dropout=kwargs.get("enc_dropout", 0.1),
            group_conv=kwargs.get("group_conv", True),
            bimamba_position=bimamba_position,
        )

        self.encoder = MambaEncoder(
            encoder_layer,
            num_layers=kwargs.get("num_encoder_layers", 6),
        )


class GatedConvBiMamba2ParallelDeformableTransformer(DeformableTransformer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        encoder_layer = GatedConvBiMamba2ParallelEncoderLayer(
            d_model=self.d_model,
            d_ffn=kwargs.get("dim_feedforward", 1024),
            gc_kernel_size=kwargs.get("gc_kernel_size", 11),
            dc_level=kwargs.get("dc_level", 2),
            dropout=kwargs.get("enc_dropout", 0.1),
            group_conv=kwargs.get("group_conv", True),
        )

        self.encoder = MambaEncoder(
            encoder_layer,
            num_layers=kwargs.get("num_encoder_layers", 6),
        )

def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

def build_deformable_transformer(args):
     return DeformableTransformer(
        d_model=args.hidden_dim,
        n_heads=args.n_heads,
        n_deform_heads=args.n_deform_heads,
        gc_kernel_size=args.gc_kernel_size,
        dc_level=args.dc_level,
        group_conv=args.group_conv,
        base_scale=args.base_scale,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward,
        enc_dropout=args.enc_dropout,
        dec_dropout=args.dec_dropout,
        attn_dropout=args.attn_dropout,
        activation=args.transformer_activation,
        return_intermediate_dec=True,
        max_queries=args.max_queries,
        fix_encoder_proposals=args.fix_encoder_proposals,
        num_feature_levels=args.num_feature_levels,
        num_sampling_levels=args.num_sampling_levels,
        dec_n_points=args.dec_n_points,
        length_ratio=args.length_ratio,
        temperature=args.temperature,
        num_classes=args.num_classes,
        query_selection_ratio=args.query_selection_ratio,
        pre_mamba_layers=args.pre_mamba_layers,
    )

def build_mamba_deformable_transformer(args):
    return MambaDeformableTransformer(
        d_model=args.hidden_dim,
        n_heads=args.n_heads,
        n_deform_heads=args.n_deform_heads,
        gc_kernel_size=args.gc_kernel_size,
        dc_level=args.dc_level,
        group_conv=args.group_conv,
        base_scale=args.base_scale,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward,
        enc_dropout=args.enc_dropout,
        dec_dropout=args.dec_dropout,
        attn_dropout=args.attn_dropout,
        activation=args.transformer_activation,
        return_intermediate_dec=True,
        max_queries=args.max_queries,
        fix_encoder_proposals=args.fix_encoder_proposals,
        num_feature_levels=args.num_feature_levels,
        num_sampling_levels=args.num_sampling_levels,
        dec_n_points=args.dec_n_points,
        length_ratio=args.length_ratio,
        temperature=args.temperature,
        num_classes=args.num_classes,
        query_selection_ratio=args.query_selection_ratio,

        # Mamba-specific
        mamba_d_state=args.mamba_d_state,
        mamba_d_conv=args.mamba_d_conv,
        mamba_expand=args.mamba_expand,
    )

def build_bimamba2_deformable_transformer(args):
    return BiMamba2DeformableTransformer(
        d_model=args.hidden_dim,
        n_heads=args.n_heads,
        n_deform_heads=args.n_deform_heads,
        gc_kernel_size=args.gc_kernel_size,
        dc_level=args.dc_level,
        group_conv=args.group_conv,
        base_scale=args.base_scale,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward,
        enc_dropout=args.enc_dropout,
        dec_dropout=args.dec_dropout,
        attn_dropout=args.attn_dropout,
        activation=args.transformer_activation,
        return_intermediate_dec=True,
        max_queries=args.max_queries,
        fix_encoder_proposals=args.fix_encoder_proposals,
        num_feature_levels=args.num_feature_levels,
        num_sampling_levels=args.num_sampling_levels,
        dec_n_points=args.dec_n_points,
        length_ratio=args.length_ratio,
        temperature=args.temperature,
        num_classes=args.num_classes,
        query_selection_ratio=args.query_selection_ratio,
        pre_mamba_layers=args.pre_mamba_layers,

        # BiMamba2-specific
        bimamba_n_layer=getattr(args, "bimamba_n_layer", 1),
        bimamba_d_state=getattr(args, "bimamba_d_state", 64),
        bimamba_d_conv=getattr(args, "bimamba_d_conv", 4),
        bimamba_expand=getattr(args, "bimamba_expand", 2),
        bimamba_headdim=getattr(args, "bimamba_headdim", 64),
        bimamba_chunk_size=getattr(args, "bimamba_chunk_size", 64),
    )

def build_gatedconv_mamba_deformable_transformer(args):
    return GatedConvMambaDeformableTransformer(
        d_model=args.hidden_dim,
        n_heads=args.n_heads,
        n_deform_heads=args.n_deform_heads,
        gc_kernel_size=args.gc_kernel_size,
        dc_level=args.dc_level,
        group_conv=args.group_conv,
        base_scale=args.base_scale,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward,
        enc_dropout=args.enc_dropout,
        dec_dropout=args.dec_dropout,
        attn_dropout=args.attn_dropout,
        activation=args.transformer_activation,
        return_intermediate_dec=True,
        max_queries=args.max_queries,
        fix_encoder_proposals=args.fix_encoder_proposals,
        num_feature_levels=args.num_feature_levels,
        num_sampling_levels=args.num_sampling_levels,
        dec_n_points=args.dec_n_points,
        length_ratio=args.length_ratio,
        temperature=args.temperature,
        num_classes=args.num_classes,
        query_selection_ratio=args.query_selection_ratio,

        # Mamba-specific
        # mamba_d_state=args.mamba_d_state,
        # mamba_d_conv=args.mamba_d_conv,
        # mamba_expand=args.mamba_expand,
    )

def build_MSmamba_GatedConv_deformable_transformer(args):
    return GatedConvMSMambaDeformableTransformer(
        d_model=args.hidden_dim,
        n_heads=args.n_heads,
        n_deform_heads=args.n_deform_heads,
        gc_kernel_size=args.gc_kernel_size,
        dc_level=args.dc_level,
        group_conv=args.group_conv,
        base_scale=args.base_scale,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward,
        enc_dropout=args.enc_dropout,
        dec_dropout=args.dec_dropout,
        attn_dropout=args.attn_dropout,
        activation=args.transformer_activation,
        return_intermediate_dec=True,
        max_queries=args.max_queries,
        fix_encoder_proposals=args.fix_encoder_proposals,
        num_feature_levels=args.num_feature_levels,
        num_sampling_levels=args.num_sampling_levels,
        dec_n_points=args.dec_n_points,
        length_ratio=args.length_ratio,
        temperature=args.temperature,
        num_classes=args.num_classes,
        query_selection_ratio=args.query_selection_ratio,

        # Mamba-specific
        mamba_d_state=args.mamba_d_state,
        mamba_d_conv=args.mamba_d_conv,
        mamba_expand=args.mamba_expand,
    )

def build_gatedconv_bimamba2_deformable_transformer(args):
    return GatedConvBiMamba2DeformableTransformer(
        d_model=args.hidden_dim,
        n_heads=args.n_heads,
        n_deform_heads=args.n_deform_heads,
        gc_kernel_size=args.gc_kernel_size,
        dc_level=args.dc_level,
        group_conv=args.group_conv,
        base_scale=args.base_scale,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward,
        enc_dropout=args.enc_dropout,
        dec_dropout=args.dec_dropout,
        attn_dropout=args.attn_dropout,
        activation=args.transformer_activation,
        return_intermediate_dec=True,
        max_queries=args.max_queries,
        fix_encoder_proposals=args.fix_encoder_proposals,
        num_feature_levels=args.num_feature_levels,
        num_sampling_levels=args.num_sampling_levels,
        dec_n_points=args.dec_n_points,
        length_ratio=args.length_ratio,
        temperature=args.temperature,
        num_classes=args.num_classes,
        query_selection_ratio=args.query_selection_ratio,
        bimamba_position=getattr(args, "bimamba_position", "G2L"),
    )


def build_gatedconv_bimamba2_parallel_deformable_transformer(args):
    return GatedConvBiMamba2ParallelDeformableTransformer(
        d_model=args.hidden_dim,
        n_heads=args.n_heads,
        n_deform_heads=args.n_deform_heads,
        gc_kernel_size=args.gc_kernel_size,
        dc_level=args.dc_level,
        group_conv=args.group_conv,
        base_scale=args.base_scale,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward,
        enc_dropout=args.enc_dropout,
        dec_dropout=args.dec_dropout,
        attn_dropout=args.attn_dropout,
        activation=args.transformer_activation,
        return_intermediate_dec=True,
        max_queries=args.max_queries,
        fix_encoder_proposals=args.fix_encoder_proposals,
        num_feature_levels=args.num_feature_levels,
        num_sampling_levels=args.num_sampling_levels,
        dec_n_points=args.dec_n_points,
        length_ratio=args.length_ratio,
        temperature=args.temperature,
        num_classes=args.num_classes,
        query_selection_ratio=args.query_selection_ratio,
    )
