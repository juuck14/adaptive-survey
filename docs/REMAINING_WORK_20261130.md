# 남은 작업과 원고 수정안 — 2026-11-30

> 과거 상태 기록. 2026-12-01부터 팀 공통 Train/Validation UUID 명단으로 재학습·재수집했다.
> 현재 설정과 제출본은 [공통 UUID 재실행 기록](SHARED_UUID_RERUN_20261201.md)을 따른다.

## 이번 판단의 기준

11월 29일 회의에 관한 사용자의 설명을 따른다. 각 방법은 각자 선택한 모델 구조와
학습 하이퍼파라미터를 사용하고 그 설정을 보고한다. 하이퍼파라미터 차이는 재실험의
독립적인 사유로 두지 않는다. 공통 평가 응답자, 저장 응답, 초기 문항, 예산과 최종
추정 기준은 유지한다. 공통 학습표본에 관한 확인과 하이퍼파라미터 선택은 별도 사항이다.

## 완료한 일

- 환경별 단일 Non-graph 모델, 응답자 bootstrap 제거, 학습 1,200명·검증 300명.
- 같은 10회 평가 표본에서 MNL과 panel MMNL 설문 수집 완료.
- Non-graph CSV 20개, 270,000행. 기존 Fixed 20개는 변경 없음.
- 전체 40개 CSV와 540,000행은 기존 팀 검증 및 원본 응답은행 대조를 통과했다.
- 이번에 첨부된 제출 ZIP과 기존 생성 ZIP의 SHA-256이 같다.
- 학습·검증과 실제 10회차 평가 UUID 합집합의 중복은 0명이다.
- 새 단일 모델 응답에 대한 최종 생성계수 Bias·RMSE는 아직 확보하지 못했다.

## 해야 할 일과 담당

| 순서 | 작업 | 담당과 완료 기준 |
|---|---|---|
| 1 | 새 응답 파일과 학습 설정 공유 | 서진: 기존 Non-graph를 교체할 20개 파일을 명확히 지정하고 설정표를 함께 전달 |
| 2 | 담당 원고를 실제 실행에 맞춤 | 서진: 최종 Overleaf 3.1, 3.4.1, 3.4.3 수정. 3.6 변경안은 작성자와 반영 |
| 3 | 공통 최종 추정 | 준욱: 새 Non-graph CSV로 MNL/panel MMNL을 추정해 9문항 Bias·RMSE 갱신 |
| 4 | 최종 결과 해석·발표 반영 | 팀: 평균계수와 개인 간 이질성 회복을 나눠 쓰고, 표·그래프에 같은 결과 버전 사용 |
| 5 | 제출 소스와 원고 정리 | 서진: 실제 단일 모델 실행 코드·설정·명령을 GitHub 검토본에 반영. 최종보고서는 팀이 통합 |

학습설정 차이만을 이유로 다른 팀원의 코드를 확보할 때까지 공유·원고 수정을 멈출
필요는 없다. 현재 판단에서 새 모델 구조나 추가 하이퍼파라미터 탐색을 시작할 근거는 없다.

## 최종 Overleaf에서 실제 확인한 수정 위치

최종 프로젝트의 2026-11-30 KST 본문을 직접 읽었다.
공유 링크의 참여 안내 화면과 달리 정규 프로젝트 URL에서는 기존 접근권한으로
편집기를 열 수 있었다. 이번에는 원격 문서 본문을 변경하지 않았다.

| 절 | 현재 원고 | 수정 내용 |
|---|---|---|
| 3.1 Research Framework | choice prediction과 population preference estimation을 동등한 평가 대상으로 서술 | 현재 주평가를 생성계수 회복으로 명시하고 네 방법의 공통 평가 조건과 방법별 학습 설정을 기술 |
| 3.4.1 Fixed efficient design | 현재 3+6 규격과 대체로 일치 | 블록 1·3·5, 공통 초기 문항과 지정 순서를 유지 |
| 3.4.3 Non-graph adaptive selection | 구조·loss·JS는 있으나 학습 인원, 단일 모델과 구체적 설정이 빠짐 | 1,200/300, 환경별 단일 모델, bootstrap 없음, 이력 0~8, 학습 설정과 선택 epoch 명시 |
| 3.6 Evaluation Protocol and Metrics | held-out NLL, full-response reference, 공통 held-out 문항이 남음 | prediction holdout 없음, 초기 응답 포함 총 9개, generator 참계수에 대한 Bias·RMSE로 교체 |
| 결과·결론 | Preliminary Results에는 generator 검증만 있음 | 최종 설문 방식 비교 결과, 해석과 한계 추가 |
| 원고 전체 | abstract와 member contribution 절이 없음 | 최종 통합 시 추가. 강의 지침에 따라 abstract 끝 GitHub 링크도 확인 |

현재 최종보고서에는 학습 5개 ensemble 문장이 없다. 다만 로컬의 기존 보고서
교체 원고에는 남아 있어 이번에 단일 모델 설명으로 갱신했다.
서로 다른 버전의 원고를 혼동하지 않는다.

교체 원고는 같은 폴더의 `seojin_final_report_sections.tex`에 있다.
각 블록을 해당 절에 따로 넣는다. 3.6은 공통 평가 절의 수정 제안이며 다른 작성자의
내용을 일괄 교체하는 작업은 하지 않았다.

## 공유할 Non-graph 학습 설정

| 항목 | 값 |
|---|---|
| 모델 | DeepSets, 환경별 1개, 응답자 bootstrap 없음 |
| 학습·validation | 1,200명·300명 |
| 입력 | 공개 프로필 더미 9개, Context, 문항 대안 속성, 공개 응답 이력 |
| 구조 | event 64차원, respondent state/query 각 32차원 |
| 이력 길이 | 학습 0~8개; 3개 이상이면 지정 초기 3문항 포함 |
| 학습목표 | 이력 밖 실제 선택의 cross-entropy; episode 안팎 평균 |
| 최적화 | AdamW, learning rate 0.001, weight decay 0.0001, batch 64 |
| 상한·조기 종료 | 120 epochs, 1,024 episodes/epoch, patience 30 |
| 모델 선택 | 고정 validation 900 episodes의 NLL |
| 선택 epoch | MNL 27, panel MMNL 41 |
| 문항 선택 | 네 가상 답변에 대한 다른 미응답 문항 평균 Weighted JS |
| 설문 | 초기 3 + 추가 6, 맥락별 500명, 환경별 10회 |
| 반복의 의미 | 고정 응답은행에서 응답자 재추출 |

## 팀에 보낼 문구 초안

> Non-graph를 생성환경별 단일 모델로 다시 학습해 설문 응답을 공유드립니다.
> 응답자 bootstrap과 5개 모델 앙상블을 제거했고, 기존 학습 1,200명·validation
> 300명과 나머지 학습 설정은 유지했습니다. 초기 3+추가 6문항,
> 맥락별 500명씩 총 1,500명 × 10회이며 MNL·Panel MMNL 각각 실행했습니다.
>
> ZIP의 Non-graph CSV 20개로 이전 Non-graph 결과를 교체해 주시면 됩니다.
> 같이 포함된 Fixed 20개는 기존과 동일합니다. 학습 설정은 README와
> experiment_summary.json에 정리했습니다. 새 응답으로 공통 최종 추정기의
> Bias·RMSE 평가를 부탁드립니다. 원고의 제 담당 부분도 이번 실행에 맞춰 수정하겠습니다.

위 문구는 초안이며 실제로 전송하지 않았다.

## 추가 분석의 범위

프로젝트의 기존 제출 규격은 9문항 응답 파일이다. 예산별 회복과 Fixed 9문항 대비
문항 절감은 팀 Notion에서 추가 분석으로 정리돼 있고 일부 결과가 이미 있다.
최종 원고에 넣기로 하면 기존 9문항 경로의 3~9문항 prefix를 공통 추정기에 넣을 수
있다. 현재 정책은 최종 예산을 입력으로 사용하지 않으므로 설문 수집을 예산마다
다시 실행할 필요가 없다. 추정과 해석은 새 단일 모델 파일로 갱신해야 한다.

GNN 0-hop ablation, 추가 학습 seed, Gaussian-mixture 생성기는 이번 제출을 끝내기 위한
새 필수 작업으로 추가하지 않는다. 논문 확장 범위는 팀이 별도로 정한다.

## 별도로 기록할 확인 사항

- 공유된 80/10/10 분할표와 현재 Non-graph의 독자 1,200/300 표본은 다르다.
  우리 학습 1,200명 중 공유 train/validation/test 소속은 986/123/91명이다.
  실제 10회 평가 응답자와의 중복은 0명이다. 공식 공통 학습표본을 사용했다고
  원고에 쓰지 않으며, 팀이 요구한 학습표본 일치 여부를 확인할 때 이 대조 결과를 사용한다.
- Notion 요약표의 기존 Non-graph panel MMNL 표준편차 RMSE 0.07644와
  예산별 표의 9문항 0.0761은 충돌한다. Fixed 기준값 0.011492 표기도
  요약표 0.11492와 다르다. 새 공통 추정 결과에서 표를 다시 생성한다.
- 실제 신규 GNN·Bayesian 코드를 확인하지 못했으므로, 구현 세부사항을
  동일하다고 단정하거나 다른 담당자의 실행 완료를 대신 인증하지 않는다.
- GitHub PR #1은 열려 있다. 단일 모델 재실험의 로컬 커밋 e3ff713은
  아직 원격에 게시되지 않았다고 실행 기록에 명시돼 있다.
- 발표는 12월 14일, 최종보고서는 12월 20일이다. 최종보고서의 본문은
  참고문헌·부록 제외 8쪽 이내이며 결론·한계, 역할 기여와 소스 링크가 필요하다.

## 근거

- [최종 Overleaf](https://www.overleaf.com/project/6af68bc34cf9908b0f983564)
- [프로젝트 공용 문서](https://docs.google.com/document/d/1ZV1PQ-watURbW9PZrfmbb0D8aNIS3syqUwEg6SMHU1I/edit)
- [팀 Survey 비교](https://app.notion.com/p/Survey-42226c4c7f2380ec8e99fc43f0002971)
- [추가분석 결과](https://app.notion.com/p/42226c4c7f2380fdbc16facc545557b3)
- [강의 안내](https://dsail.kaist.ac.kr/courses/ds535-2026f/)
- 로컬 단일 모델 실행·검증 기록: docs/SINGLE_MODEL_RERUN_20261129.md,
  ../rerun_20261129/report/experiment_summary.json 및 delivery_audit.json.
