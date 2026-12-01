# Non-graph 단일 모델 재실험 — 2026-11-29

> 과거 상태 기록. 2026-12-01부터 팀 공통 Train/Validation UUID 명단으로 재학습·재수집했다.
> 현재 설정과 제출본은 [공통 UUID 재실행 기록](SHARED_UUID_RERUN_20261201.md)을 따른다.

기존 5개 bootstrap ensemble을 생성환경별 단일 모델로 바꾸고, 동일한 학습
1,200명 전체를 사용했다. Validation 300명, 응답은행, 10회 평가 표본,
초기 3 + 이후 6문항, Weighted JS와 나머지 학습 설정은 유지했다.

## 학습

| 환경 | 선택 epoch | 실행 epoch | Validation NLL | 선택 모델이 사용한 응답자 / 응답자–맥락 |
|---|---:|---:|---:|---:|
| mnl | 27 | 57 | 1.168961 | 1,200 / 3,600 |
| panel_mmnl | 41 | 71 | 1.127384 | 1,200 / 3,600 |

학습 상한은 120 epochs × 1,024 episodes, batch 64, AdamW learning rate
0.001, weight decay 0.0001, patience 30, seed 20261118이다. 응답자
bootstrap을 적용하지 않았고 전체 학습 pool에서 이력 episode를 추출했다.
학습·validation UUID와 validation episode bank의 해시는 원래 실행과 같다.
표의 NLL은 checkpoint 선택에 사용한 진단이다.

## 설문 수집과 검증

- MNL과 panel MMNL 각각 10회, 회차당 맥락별 500명·총 1,500명.
- 새 Non-graph CSV 20개·270,000행을 생성했다.
- 기존 Fixed CSV 20개·270,000행을 그대로 포함했다. 원본과 파일 해시가 같다.
- 전체 40개 CSV·540,000행이 팀 검증기와 원본 표본·응답은행 대조를 통과했다.
- 학습·validation과 평가 UUID 중복은 0명이다.
- 코드 테스트 151개가 통과했다.
- 환경별 맥락당 2명 pilot에서 원래 계산과 가속 계산의 선택 문항·응답이 일치했다.

최종 생성 계수의 Bias·RMSE는 이번 수집 응답을 팀 공통 MNL/panel MMNL
추정기에 입력해 계산한다.

## 재실행

기존 `adaptive_survey_team_results_20261118.zip`을 `original/`에 풀고 실행한다.
출력 경로는 기존 결과와 분리해야 한다.

```bash
python scripts/train_single_team.py --original original --output checkpoints --generator mnl
python scripts/train_single_team.py --original original --output checkpoints --generator panel_mmnl
python scripts/collect_single_team.py --original original --checkpoints checkpoints --output collection --workers 4
python scripts/run_team_handoff.py collect --output collection/responses --handoff original/reproducibility/prepared/handoff
python scripts/audit_team_delivery.py --prepared original/reproducibility/prepared --delivery collection/responses --output delivery_audit.json
```

일반 학습 CLI에서도 `--ensemble 1 --no-bootstrap`을 함께 지정한다.
이 기록 작성 당시에는 `--ensemble 1`만 지정하면 bootstrap 설정이 유지됐다.
현재 팀 CLI 기본값은 단일 모델·bootstrap 없음이다.
