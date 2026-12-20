#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ViT-Small (ImageNet pretrained) + 과거 state 토큰 -> CLS -> [Angle(t), Speed(t)] 회귀

토큰 배치 (총 1 + 8 + 196 = 205 토큰)
  [CLS] [S t-4][A t-4][S t-3][A t-3][S t-2][A t-2][S t-1][A t-1] [patch x196]

  - state 스칼라 1개 = 토큰 1개
      token_k = Linear(1 -> 384)(value_k) + slot_emb_k
    slot_emb 이 "이게 몇 스텝 전 speed/angle 인지" 를 알려주는 위치 임베딩 역할
  - 패치/CLS 는 timm 의 원래 pos_embed 를 그대로 사용 (pretrained 가중치 보존)
  - state 토큰도 12개 블록 전체를 같이 통과 -> self-attention 으로 이미지와 섞임
  - 마지막에 CLS 토큰만 떼서 head 로 2개 회귀
"""

import torch
import torch.nn as nn
import timm

try:
    from .vit_state_common import STATE_DIM
except ImportError:
    from vit_state_common import STATE_DIM


class ViTStateDriver(nn.Module):

    def __init__(self, backbone='vit_small_patch16_224', pretrained=True,
                 state_dim=STATE_DIM, head_hidden=256, head_drop=0.1):
        super().__init__()
        self.vit = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        d = self.vit.embed_dim                     # ViT-S = 384
        self.state_dim = state_dim

        self.state_proj = nn.Linear(1, d)          # 스칼라 -> 토큰 (모든 슬롯 공유)
        self.state_slot = nn.Parameter(torch.zeros(1, state_dim, d))
        nn.init.trunc_normal_(self.state_slot, std=0.02)

        self.head = nn.Sequential(
            nn.Linear(d, head_hidden),
            nn.GELU(),
            nn.Dropout(head_drop),
            nn.Linear(head_hidden, 2),
            nn.Tanh(),                             # [A(t), S(t)] 정규화값 -1..1
        )

    def new_parameters(self):
        """backbone 이 아닌 새로 만든 파라미터 (높은 lr 용)"""
        return [self.state_slot] + list(self.state_proj.parameters()) + list(self.head.parameters())

    def forward(self, image, state):
        v = self.vit
        x = v.patch_embed(image)                   # (B,196,D)
        x = v._pos_embed(x)                        # (B,197,D)  CLS + pos_embed
        x = v.patch_drop(x)
        x = v.norm_pre(x)

        s = self.state_proj(state.unsqueeze(-1)) + self.state_slot   # (B,8,D)
        x = torch.cat([x[:, :1], s, x[:, 1:]], dim=1)                # (B,205,D)

        x = v.blocks(x)
        x = v.norm(x)
        cls = x[:, 0]                              # CLS 만 똑 떼기
        return self.head(cls)                      # (B,2)
