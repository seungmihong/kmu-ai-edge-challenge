# KMU AI-Edge Challenge | ViT State Driving

**2026 제9회 국민대학교 자율주행 경진대회 — AI-엣지 챌린지**

전방 카메라 이미지와 과거 4개 시점의 속도·조향 명령을 사용해 현재 조향과 속도를 예측하는 자율주행 모델을 구현했다.

- 실물 차량 주행 기록: **104.94초 (1분 44.94초)**
- 플랫폼: Xycar · ROS 2 Humble · Jetson
- 대회: [국민대학교 자율주행 경진대회](https://auto-contest.kookmin.ac.kr/)

## ViT-Small + State Tokens

```
Image[t]                 -> Patch embedding (196 tokens)
S[t-4], A[t-4], ...,
S[t-1], A[t-1]           -> Linear projection + slot embedding (8 tokens)
                            |
                    [CLS | State | Patches] (205 tokens)
                            |
                    ViT-Small (ImageNet pretrained)
                            |
                    CLS -> Regression head -> Angle[t], Speed[t]
```

- `vit_small_patch16_224`, 224×224 RGB, ImageNet normalization
- 8개 state 토큰을 이미지 토큰과 함께 Transformer 12개 블록에 입력
- 조향·속도 동시 회귀, 추론 시 이전 명령을 다음 프레임의 state로 사용
- YOLO + CNN 신호등 분류, 적색 정지 및 좌회전 숏컷 정책 연동

## Repository

| Path | Description |
|---|---|
| `train_vit_state.ipynb` | 모델 학습, 검증, ONNX export |
| `vit_state/vit_state_model.py` | ViT-Small + state token 회귀 모델 |
| `vit_state/vit_state_common.py` | 공통 전처리 및 state 규약 |
| `vit_state/vit_drive_core.py` | ONNX 추론, history, 신호등 및 숏컷 미션 |
| `vit_state/vit_drive_node.py` | ROS2 실차 통신 |
| `data/` | 수동주행 CSV 21세션, 19,525개 기록 (이미지 제외) |

학습 영상과 ONNX 가중치는 용량상 포함하지 않았다. 첨부 로그는 최종 speed35 학습 데이터 전체가 아니다.

[실행 방법](docs/setup.md) · [트랙 및 미션](docs/track.md)

**Tools:** PyTorch · timm · ONNX Runtime · OpenCV · ROS 2 · Vision Transformer
