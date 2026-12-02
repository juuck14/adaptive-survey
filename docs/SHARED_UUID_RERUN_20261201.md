# 공통 Train/Validation UUID 재실행 — 2026-12-01

> 이 기록은 12월 1일 실행의 이력이다. 현재 제출본은 [12월 2일 통일 재실행](HARMONIZED_RERUN_20261202.md)을 따른다.

팀 공통 `train_uuids.csv` 1,200명과 `validation_uuids.csv` 300명을 그대로 사용해
MNL·panel MMNL의 Non-graph 모델을 각각 다시 학습했다. 모델은 환경별 하나이며
respondent bootstrap을 적용하지 않는다. 방법별 구조와 하이퍼파라미터는 각 방법의
설정을 사용한다. 이 실행이 11월 29일 독자 학습 명단의 제출본을 대체한다.

## 공통 명단과 응답 출처

- Train/Val 중복 0명, 평가 10회 UUID 합집합 14,407명과의 중복 0명.
- 이전 Train과 겹치는 응답자는 3명, 이전 Validation과 겹치는 응답자는 0명이다.
- 평가 표본은 기존 `sampled_respondents_rep01.csv`부터 `rep10.csv`까지 그대로 사용했다.
- 프로필은 공유 `nemotron_mapped.csv` 원본이며 평가 표본 manifest의 SHA-256과 일치했다.
- 저장 응답은 공유 `Nemotron_Split_80_10_10.zip`의 세 response CSV를 모두 읽어 가져왔다.
  공통 명단의 소속은 첨부한 두 명단이 결정한다. 아카이브의 과거 80/10/10 분할을 다시 적용하지 않는다.
- 새 인덱스의 평가 응답 265,842행은 이전 인덱스의 UUID·문항·MNL/MMNL 선택과 모두 일치했다.
- 학습·검증용 1,500명은 각각 전체 54문항을 보유한다. 필요한 응답 인덱스는 총 346,842행이다.

| 파일 | SHA-256 |
|---|---|
| `train_uuids.csv` | `bc5b632148470fde0d07e71e6a5242116c4b12f7808acb7f341c07d5ecce65df` |
| `validation_uuids.csv` | `efed887e90840fb972f366bc52b854d1daa516525e951c6c79111eb3b86884ad` |
| 응답 split ZIP | `7cf1a73438d9c2994c635d2fbaa6b98abc8d291ecb08a7dd344ee92d406ec2d5` |
| 원본 프로필 | `610d828bd8de8e9d4ce37a0fa87464b6f3644fee7fb2e1eaf6694d450da45155` |

원시 UUID·응답·체크포인트는 비공개 재현본에 포함한다. 저장소에는 코드·설계·원고와
명단 해시·집계 검증 기록을 남긴다.

## 학습 설정과 체크포인트

| 설정 | 값 |
|---|---|
| 예측기 | DeepSets conditional choice, 환경별 단일 모델 |
| Event / state / query 차원 | 64 / 32 / 32 |
| 학습 loss | 이력 밖 문항의 cross-entropy, episode별 평균 |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001 |
| Batch / epoch당 episodes | 64 / 1,024 |
| 상한 / patience | 120 epochs / 30 |
| Validation | 공통 300명 × 3맥락의 고정 900 episodes, NLL로 선택 |
| 이력 길이 | 0~8, 길이 3 이상이면 지정 초기 3문항 포함 |
| Seed | 20261118 |
| Bootstrap / ensemble | 없음 / 1 |

| 환경 | 선택 epoch | 실행 epoch | Validation NLL | 선택 모델의 학습 응답자 / 응답자–맥락 |
|---|---:|---:|---:|---:|
| MNL | 30 | 60 | 1.158547 | 1,200 / 3,600 |
| panel MMNL | 64 | 94 | 1.134788 | 1,200 / 3,600 |

NLL은 체크포인트 선택 기록이다. 최종 비교는 수집 응답에 공통 MNL/panel MMNL 추정기를
적용한 생성 계수 회복 Bias·RMSE로 진행한다.

## 설문과 검증

평가는 환경별 10회, 회차당 Context별 500명·총 1,500명이다. 공통 초기 3문항과
추가 6문항으로 총 9응답을 수집하며 prediction holdout은 없다.
Non-graph는 기존 Weighted JS로 선택하고, Fixed는 지정 원래 블록을 사용한다.
공통 명단·문항 설계·저장 응답 외의 방법별 학습 설정을 같게 만들지는 않는다.

실행별 검증과 최종 집계는 [집계 JSON](SHARED_UUID_RERUN_20261201.json)에 기록한다.
Fixed 20회와 Non-graph 20회, 총 40개 CSV·540,000행이 팀 검증기와
원본 표본·저장 응답 전수 대조를 통과했다. Fixed 20개 파일의 문항·응답·응답자 정보는
이전과 같으며, 실제 측정값인 `selection_time_ms`만 달라질 수 있다.
새 Non-graph 20개 파일의 체크포인트 해시를 이번 두 모델과 대조했다.
명단 고정·누수 차단·준비 이후 명단 변경 검사 등을 포함한 테스트 154개가 통과했다.
두 환경의 pilot에서 일반 계산과 가속 계산의 선택 문항·공개 응답이 같았고,
선택 점수 차이는 각각 약 5.3e-12, 2.6e-9였다.

## 재현

private 입력 디렉터리에 원본 프로필·tasks·평가 표본 10개·sampling manifest·reserved 목록을 둔다.
상세 파일 구성은 [팀 실행 안내](TEAM_HANDOFF_20261112.md)를 따른다.

```bash
python scripts/run_team_handoff.py prepare \
  --inputs /local/team-inputs --handoff configs/team_20261112 \
  --train-uuids /local/train_uuids.csv --validation-uuids /local/validation_uuids.csv \
  --response-bank /local/Nemotron_Split_80_10_10.zip --output outputs/shared/prepared
python scripts/run_team_handoff.py train --prepared outputs/shared/prepared \
  --generator mnl --checkpoint outputs/shared/checkpoints/mnl.pt --ensemble 1 --no-bootstrap
python scripts/run_team_handoff.py train --prepared outputs/shared/prepared \
  --generator panel_mmnl --checkpoint outputs/shared/checkpoints/panel_mmnl.pt --ensemble 1 --no-bootstrap
python scripts/collect_single_team.py --prepared outputs/shared/prepared \
  --checkpoints outputs/shared/checkpoints --output outputs/shared/collection --workers 4
python scripts/run_team_handoff.py collect --output outputs/shared/collection/responses \
  --handoff configs/team_20261112
python scripts/audit_team_delivery.py --prepared outputs/shared/prepared \
  --delivery outputs/shared/collection/responses --output outputs/shared/delivery_audit.json
```

준비 단계는 명단을 필수로 받고 중복·누락·분할 겹침·평가 누수를 검사한다.
학습·실행 시에도 명단 CSV의 해시와 실제 목록을 다시 대조한다.
기존 prepared와 제출 응답은 보존하고 새 출력 경로를 사용한다.

보고서 교체용 문안은 `seojin_final_report_sections.tex`의 Framework·Fixed·Non-graph·Evaluation
블록과 `non_graph_final_report.tex`에 반영했다. 공통 UUID와 방법별 설정 사용 원칙,
초기 3+추가 6·저장 응답·공통 최종 추정 절차를 함께 명시했다.
