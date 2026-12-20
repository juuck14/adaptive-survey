# 검증 에피소드·최대 이력 통일 재실행 — 2026-12-02

> 현재 제출본은 [학습 시드 2026 적용 재실행](SEED2026_RERUN_20261202.md)을 따른다.

11월 30일 팀 공유 비교표의 기존 GNN 설정에 맞춰 Non-graph를 재학습하고
MNL·panel MMNL의 10회 설문을 다시 수집했다. 이 제출본이 12월 1일 제출본을 대체한다.

| 설정 | 12월 1일 Non-graph | 이번 Non-graph | 비교표의 GNN |
|---|---:|---:|---:|
| 고정 검증 에피소드 | 900 | 720 | 720 |
| 학습·검증 최대 응답 이력 | 8 | 9 | 9 |

공통 Train 1,200명·Validation 300명, 평가 10회 명단, 문항 설계와 응답은행은
12월 1일 재현본과 같다. `prepared.json`과 준비 입력의 해시도 일치한다.
학습 설정에서 바뀐 값은 위 두 개이며, 환경별 단일 모델·bootstrap 없음,
AdamW 0.001, weight decay 0.0001, batch 64, epoch당 1,024 episodes,
상한 120 epochs·patience 30·seed 20261118을 유지했다.

## 학습 결과

| 환경 | 선택 epoch | 실행 epoch | Validation NLL | 선택 모델의 응답자 / 응답자–맥락 수 |
|---|---:|---:|---:|---:|
| mnl | 16 | 46 | 1.154642 | 1,200 / 3,577 |
| panel_mmnl | 116 | 120 | 1.131692 | 1,200 / 3,600 |

Validation 명단은 공통 300명이며, 고정 seed로 뽑은 720 에피소드에는
299명의 서로 다른 응답자가 포함된다. 맥락별 에피소드 수는 Transfer 241,
Layover 243, Stopover 236이다. 길이는 0~9에서 추출하며, 3개 이상이면
지정 초기 3문항을 포함한다. 이력 문항과 예측 대상은 겹치지 않는다.
NLL은 checkpoint 선택 기록이며, 이전 900개 검증 은행의 NLL과 직접 비교하지 않는다.
Panel MMNL은 사전 지정한 120 epoch 상한에서 종료했다.

## 설문과 검증

- 환경별 10회, 회차당 Context별 500명·총 1,500명, 초기 3문항 + 추가 6문항.
- Fixed 20개와 Non-graph 20개, 총 40개 CSV·540,000행을 새로 생성했다.
- 40개 모두 팀 검증기와 원본 표본·저장 응답 전수 대조를 통과했다.
- Train/Validation 겹침과 평가 응답자 겹침은 모두 0명이다.
- Non-graph 20개 파일의 checkpoint 해시가 이번 두 모델과 일치한다.
- Fixed 20개 파일의 문항·응답·프로필은 이전과 같으며, 측정 시간은 새 실행값이다.
- 두 환경의 Context별 2명 pilot에서 일반·가속 계산의 선택 경로와 응답이 일치했다.
- 자동 테스트 155개와 실제 입력으로 실행한 소규모 CLI 검증이 통과했다.

최종 생성 계수 회복 Bias·RMSE는 새 응답 CSV를 팀의 공통 추정기에 넣어 계산한다.
상세 수치·해시·실행별 검증은 [집계 JSON](HARMONIZED_RERUN_20261202.json)에 있다.

## 재현

비공개 재현 ZIP의 `SOURCE_REVISION.txt`에 기록된 저장소 코드를 ZIP을 푼 위치의
`source`에 준비하고, 그 디렉터리에서 아래 명령을 실행한다.
저장소는 `https://github.com/juuck14/adaptive-survey`이며,
준비 입력과 새 체크포인트는 재현 ZIP의 `prepared`와 `checkpoints`에 포함돼 있다.

```bash
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 scipy==1.17.0
python -m pip install -e '.[dev]'
python scripts/run_team_handoff.py train --prepared ../prepared \
  --generator mnl --checkpoint ../new/checkpoints/mnl.pt \
  --validation-episodes 720 --max-history 9 --ensemble 1 --no-bootstrap --seed 20261118
python scripts/run_team_handoff.py train --prepared ../prepared \
  --generator panel_mmnl --checkpoint ../new/checkpoints/panel_mmnl.pt \
  --validation-episodes 720 --max-history 9 --ensemble 1 --no-bootstrap --seed 20261118
python scripts/collect_single_team.py --prepared ../prepared \
  --checkpoints ../new/checkpoints --output ../new/collection --workers 4
python scripts/run_team_handoff.py collect --output ../new/collection/responses \
  --handoff configs/team_20261112
python scripts/audit_team_delivery.py --prepared ../prepared \
  --delivery ../new/collection/responses --output ../new/delivery_audit.json
```

실행 환경은 Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.15.0+cpu였다.
보고서용 두 TeX 원고에도 720 에피소드·이력 0~9와 새 선택 epoch를 반영했다.
