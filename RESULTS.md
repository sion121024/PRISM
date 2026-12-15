# PRISM — 최신 결과 정리 (2026-12)

> "지각·기억·추론·행동은 전부 같은 에너지 함수 E를 경사하강하는 것."

이 문서는 실험 결과를 한곳에 모은 요약입니다. 설계와 사용법은 `README.md`,
핵심 패키지만 필요하면 `prism-core` 브랜치를 보세요.

## 한눈에 보기

| 영역 | 최신 결과 | 스크립트 |
|------|-----------|----------|
| 추론 (CPU) | 연상회상 n_pairs=12: PRISM **0.151** vs Mamba 0.110 (공정 매칭, PRISM이 params 적음) | `stage19b_reasoning_fair.py` |
| 추론 (GPU) | PRISM 147K vs Mamba 140K: **4/5 난이도 승** | `stage21_reasoning_scaleup.py` |
| char-LM | PRISM 7.58 vs Mamba 6.45 ppl (Mamba 우세) | `stage16_converge.py` |
| char-LM (GPU) | PRISM 4M params, enwik8 안정 학습 (T4 5.4GB) | `stage20_gpu_scaleup.py` |
| 멀티모달 | 시각 항 추가 → ppl 3.81 → 3.22 | `verify_multimodal.py` |
| 행동 슬롯 | 행동 정확도 Full **0.71** vs 시각 제거 0.23 (우연 0.20) | `verify_action.py` |
| 한·영 언어 | 12M params, 두 언어 모두 문장 수준 생성 (한 286 / 영 107 ppl) | `stage23_bilingual_fluent.py` |
| 효율 | diag_scan: K=64에서 순차 대비 151× 빠름 (선형 decoder) | `bench_diag_scan.py` |

## 1. 추론 — PRISM의 강점

연상 회상(key-value 쌍을 기억했다가 질의 key로 value를 꺼내기). 난이도(n_pairs)가 오를수록
Mamba는 급락하고 PRISM은 천천히 떨어집니다. 명시적 Hebbian 기억 `M`이 부하에 강하기 때문입니다.

**GPU 스케일업** (Kaggle T4, key/val vocab 32, 우연 = 0.031)

| n_pairs | PRISM (147K) | Mamba (140K) | 승자 |
|---------|-------------|-------------|------|
| 8 | 0.199 | 0.316 | Mamba |
| 12 | 0.148 | 0.088 | PRISM |
| 16 | 0.129 | 0.059 | PRISM |
| 20 | 0.097 | 0.042 | PRISM |
| 24 | 0.089 | 0.039 | PRISM |

쉬운 난이도에서는 Mamba가 이기고, 어려워질수록 PRISM이 이깁니다. 같은 패턴이 CPU 실험
(Stage 17·19b)에서도 나왔습니다. 이번 GPU 실험에서 추론 시 K를 1→8로 늘려도 정확도는
오르지 않았습니다(0.090 → 0.081). 이 과제는 K=1~2에서 이미 수렴합니다.

## 2. 멀티모달과 행동 (Stage 5)

시각·행동을 별도 fusion 네트워크 없이 **에너지 E에 항을 하나씩 더하는** 방식으로 넣었습니다
(`prism/agent.py`).

결정 과제: 행동 = (이미지 속 숫자 + 텍스트 속 숫자 k) mod 5. 두 모달리티가 모두 있어야 풀립니다.

| 변형 | 행동 정확도 |
|------|-------------|
| Full (시각 + 행동 결합) | 0.71 |
| 시각 제거 | 0.23 (우연 수준) |
| 행동을 에너지에 결합하지 않음 | 0.76 |

- 시각을 빼면 우연 수준으로 떨어지므로, 같은 에너지 하강이 두 모달리티를 합쳐 행동을 만든다는 것이 확인됩니다.
- 행동을 에너지 항으로 결합해도 단순 readout보다 낫지는 않았습니다.
- 학습이 약 10 epoch까지 우연에 머물다 갑자기 오르는 지연 점화형이고, seed에 따라 최종 정확도가 0.40~0.79로 흔들립니다.

## 3. 한국어 + 영어 (Stage 4 언어)

| 버전 | 구성 | 결과 |
|------|------|------|
| 바이트 | 614K, 토크나이저 없음 | 단어 조각 수준 (한 2.84 / 영 3.41 bpc) |
| v1 | 12M, ByteLevel BPE, 영어 enwik8 | 한국어 문장 생성, 영어는 위키 마크업 섞임 |
| v2 | + Simple English Wikipedia, repetition penalty | 두 언어 문장 생성, 언어가 섞이는 문제 |
| **v3** | + 언어 태그 `<ko>` / `<en>` | 한국어 프롬프트 → 한국어, 영어 → 영어 |

v3 설정: d=640, emb 256, vocab 12000, K=3, 한국어 kcbert 30MB + Simple English Wikipedia 30MB,
12 epoch, T4에서 약 2.5시간. 최종 ppl: 한국어 286, 영어 107.

v3 생성 예시:

- 한국어: "나는 어제부터 시작해야되요? 진짜...참나와서 사죄도 안나오네. 이럴줄 알고 있었을건데.."
- 영어: "In the morning of Jordan, where they had to have been lost. ... It has three children that her owns on January..."

에너지 코어는 바꾸지 않았습니다. 바뀐 것은 입력 단위(바이트 → 서브워드), 언어 태그, 생성 시
repetition penalty뿐입니다.

한계:
- 한국어 데이터가 뉴스 댓글(kcbert)이라 내용이 정치 댓글 말투로 치우칩니다.
- 영어는 문법은 맞지만 의미가 자주 어긋나고, 지어낸 고유명사가 나옵니다.
- 한국어 프롬프트에서 영어 조각이 드물게 섞이는 경우가 남아 있습니다.

## 4. 한계와 해석

- **학습이 GPU에 불리합니다.** 토큰을 하나씩 순서대로 처리하고, 토큰마다 K번 에너지를 내려갑니다.
  재귀가 비선형이라 Mamba처럼 병렬 scan으로 바꿀 수 없습니다. 12M 모델이 T4에서 약 14,000 tok/s입니다.
- **규모**: 원래 목표였던 50~150M은 단일 T4 예산으로 도달하지 못했습니다. 가장 큰 학습은 12M입니다.
- **추론 시 비용은 일정합니다.** 고정 크기 상태만 들고 다니므로 토큰당 계산·메모리가 문맥 길이와 무관합니다.
- 따라서 PRISM이 맞는 자리는 대규모 언어 모델이 아니라, 적은 파라미터로 기억·추론이 필요하거나
  지각과 행동을 한 모델에서 바로 내야 하는 경우입니다.

## 5. 재현 방법

로컬 확인(CPU, 몇 분):

```bash
pip install -r requirements.txt
python verify_convergence.py                 # 에너지 수렴
python verify_action.py --epochs 15          # 텍스트+시각+행동
python stage21_reasoning_scaleup.py --smoke  # 추론 파이프라인
python stage23_bilingual_fluent.py --smoke   # 한·영 파이프라인 (pip install tokenizers 필요)
```

GPU 실행은 Kaggle T4에서 했습니다. 필요한 것:
- `~/.kaggle/kaggle.json` (레거시 API 키)
- 커널 메타데이터에 `"machine_shape": "NvidiaTeslaT4"` (P100은 Kaggle 기본 torch와 호환되지 않음)
- 데이터셋: `nguyenatu/enwik8`, `junbumlee/kcbert-pretraining-corpus-korean-news-comments`,
  `ffatty/plain-text-wikipedia-simpleenglish`

v3 학습 명령(커널 안):

```bash
python stage23_bilingual_fluent.py --device cuda --d 640 --emb_dim 256 --K 3 --mem_rank 64 \
  --n_layers 1 --vocab 12000 --ko_mb 30 --en_mb 30 --block_size 128 --batch_size 160 \
  --tbptt 64 --epochs 12 --lr 8e-4 --save /kaggle/working/bilingual_v3.pt
```

학습된 가중치(`bilingual_v3.pt`)는 Kaggle 커널 `sion1210/prism-fluent-v3`의 출력에 있습니다.
Kaggle 웹 UI에서 받을 수 있고, 로컬 추론은 `sample_bilingual.py`를 쓰면 됩니다.
