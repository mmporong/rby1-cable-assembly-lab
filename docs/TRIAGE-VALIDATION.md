# RBY1 로그에 RL Triage를 적용한 검증

2026-11-14 로컬 검증. 입력 어댑터와 기존 Nemotron 3.5 에이전트의 실제 호출은 연결됐다. 다만 RBY1 조립 문제의 원인 확정·검사 실행·교정·회복은 입증되지 않았다. 기존 에이전트를 그대로 적용해 자동 교정에 사용할 단계는 아니다.

## 실행 범위와 결과

기존 시뮬레이션에서 생성한 실패 2건과 성공 1건을 사용했다. PROGRESS에 이력이 있는 개발 사례이며, 새 seed 보류 평가나 새 시뮬레이션이 아니다. 모델에는 각 실행에서 추출한 측정 요약과 설정 사실만 제공했다. 과거 사람의 진단, 수정 내역, 다른 사례의 결과는 입력에 넣지 않았다.

| 입력 | 실제 처리 | 판정 |
|---|---|---|
| `w1-20261106` 금지 접촉 실패 | 모델 호출 4회, 근거 조회 후 접촉 검사 제안 | `premise_not_true`로 가설 등록 거절, `HOLD` |
| `r1-f-20261106` 시간 초과 실패 | 모델 호출 5회, 수치 전제가 검증된 가설 2개 등록 | `hypotheses_only`; `runtime_com_state`는 `host_execution_unsupported` |
| `hq4-20261106` 성공 | 호스트 gate가 진단 패킷 생성을 생략 | `no_intervention_success`, 모델 호출 0회 |

모델 호출은 합계 9회다. 성공 gate는 호스트 규칙의 결과이며 모델이 정상 상태를 판별했다는 증거가 아니다. 실행된 검사, 적용된 교정, 새 시뮬레이션은 모두 0건이다. 실물 로봇은 구동하지 않았다. 의미 검증 실패에 대한 재시도는 하지 않았다.

실제 호출은 어댑터 commit `7373bae`에서 수행했다. 검수 뒤 요약 평균 구간을 기존 `extract_tb.py`의 `max(1, n//5)`와 맞추고, 중복 종료 판정의 모순을 차단했다. 보강본은 새 v2 폴더에서 CPU 변환과 기존 에이전트 prepare를 확인했다. v2 모델 재평가는 수행하지 않았으며 v1 결과를 보강본의 모델 성능으로 주장하지 않는다.

## 무엇이 부족한가

1. 기존 프롬프트는 실패한 RL 학습을 전제한다. RBY1은 고정 베이스 기준 제어를 사용하고 학습·정책 체크포인트가 없다. 입력에는 차이를 명시했지만 프롬프트와 등록 검사 목록은 변경하지 않았다.
2. 등록 검사는 무게중심·보상·접촉·베이스 reset이다. 양팔 IK, 파지 자세 변화, 소켓 목표 도달 전 INSERT 진입, 삽입 깊이 진행을 검사하는 RBY1 실행 어댑터는 없다.
3. 시간 초과 사례의 수치 비교가 참이어도 원인 설명까지 검증된 것은 아니다. 모델은 횡오차가 감소했다는 근거로 가설을 만들고 무게중심 검사에 0.5m 등의 분기 기준을 제안했다. 해당 수치와 원인 구분의 물리적 근거는 검증되지 않았다.
4. 접촉 사례의 trace에는 단일 종료 표본 요약을 실행 마지막 20%의 지속 접촉처럼 설명한 문장이 보인다. 그러나 trace가 인자를 잘라 기록하므로 거절된 전제 전체는 복원할 수 없다. 확정 가능한 거절 분류는 `premise_not_true`다.
5. 원본 SHA는 export 시점에 기록된다. downstream은 파생 telemetry/configuration/context를 해시로 검증하며, 원본 report가 나중에 변경됐는지 다시 검사하지 않는다.

후속 개선 검증에는 RBY1용 검사 계약과 읽기 전용 실행 어댑터가 필요하다. 변경 동결 후 새 시뮬레이션 사례로 검사 선택·실행·원인 구분을 평가해야 한다. 교정 효과는 같은 조건의 전후 실행과 고정된 독립 평가로 확인해야 한다. 현재 결과는 그 증거를 대신하지 않는다.

## 로컬 증거

경로는 저장소 루트 기준이다. 원본과 전체 모델 실행 기록은 비추적 파일로 유지한다.

- 원본: `.omx/evidence/{w1-20261106,r1-f-20261106,hq4-20261106}/results/height/`
- 종합 수치·소스 해시: `artifacts/triage-20261114-v1/validation-summary.json`
- 접촉 실패: `artifacts/triage-20261114-v1/contact-live/execution/record.json`, `bounded-session.json`
- 시간 초과: `artifacts/triage-20261114-v1/timeout-live/workspace/preregistrations/grounded_active_assessments/user_run.json`
- 호출 수·토큰: 각 `*-live/execution/events.json`, `record.json`
- 보강본 변환·prepare: `artifacts/triage-20261114-v2/`
- 최종 CPU 검사: `artifacts/triage-20261114-v1/pytest-final.log` — **231 passed, 1 skipped**

집중 검사는 11개 통과했다. 별도 검수에서 원본과 변환된 접촉력·step·terminal 값 및 SHA 일치를 확인했다. 전체 검사는 최초에 고정 에셋 경로 미설정으로 15개 실패했고, 아래 환경변수로 실제 에셋 위치를 지정한 뒤 통과했다.

## 재현 방법

PowerShell CPU 변환 및 검증:

```powershell
cd "$HOME/rby1-cable-assembly-lab"
$env:RBY1_FROZEN_SOURCE_ROOT = "$HOME/rby1-frozen-104721a"
& ./.venv/Scripts/python.exe -m pytest -q
& ./.venv/Scripts/python.exe -m rby1_cable_assembly.triage `
  --run-dir .omx/evidence/w1-20261106/results/height `
  --out artifacts/triage-new/contact
```

출력 폴더는 새 이름이어야 한다. `gate.json`이 `eligible_failure`인 경우에만 `run/telemetry.json`, `run/configuration.json`, `run/context.json`, `task-context.json`이 생긴다. 성공·무효 기록에는 gate만 생긴다. 결측을 0으로 채우지 않으며 일부 표본에서 누락된 측정 series는 제외한다. 단위는 metric 이름의 `_m`, `_rad`, `_n` 접미사에 보존한다. 종료 측정은 별도 `terminal/` 그룹이다. 표본 수 1의 요약을 지속시간 근거로 사용하면 안 된다.

생성된 `run`과 `task-context.json`을 기존 `rl_triage.nemotron35_entry_v2`의 `--run-dir`, `--task-context`에 전달한다. `--out`은 입력과 겹치지 않는 새 형제 폴더를 지정한다. `--prepare-only`는 API를 호출하지 않는다. `--execute`는 NVIDIA API에 측정 요약·선택된 설정 사실을 전송한다. 이번 실제 호출은 기존 WSL Ubuntu 환경 `~/.venvs/rl-triage/bin/python`과 `~/.config/nvidia/env`를 사용했다. 키는 로그·저장소에 기록하지 않았다.
