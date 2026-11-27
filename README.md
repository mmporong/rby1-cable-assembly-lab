# RB-Y1 Cable Assembly Lab

높이가 바뀌는 작업대에서 케이블이 붙은 플러그와 어댑터를 양손으로 회수하고, 상체 자세를 조정해 한곳으로 모아 연결하는 Isaac Sim 실험 프로젝트다.

현재 기본 장면은 플러그와 어댑터를 같은 작업대 상면에 놓고, 2m 케이블을 작업대 오른쪽 모서리 아래로 내려 자유단이 바닥에 닿게 구성한다. 별도 받침·레일·트레이·가이드는 사용하지 않는다. 케이블의 길이와 바닥 접촉 초기 형상은 CPU 기하 검사와 Isaac 실행으로 확인했다.

이전에 수행한 힘 전달 A/B 검사와 q/r/s/t 높이 실행은 받침대와 0.35m 케이블을 사용한 구버전 장면의 기록이다. 같은 초기 물체 자세와 seed를 쓴 명목 paired 실행에서 케이블 없는 조건은 삽입에 성공했고 물리 케이블 조건은 실패했지만, 이 결과를 현재 2m 케이블 장면의 성능으로 해석하지 않는다.

## 현재 결과

2026-11-06 기준 제어로 9개 높이 case 전부에서 독립 평가 `valid=true`, `success=true`를 받았다. 평가식과 기준값은 고정 소스 그대로다. 제어기 commit은 `5f694ec` 하나로 고정했고 train 5개, dev 2개, eval 2개를 CPU 물리로 실행했다. 케이블은 플러그 뒤에서 로봇 오른쪽 모서리까지 곧게 뻗은 뒤 바닥으로 내려간다. 고정구는 쓰지 않는다. 강화학습은 쓰지 않았다.

| 항목 | 결과 |
|---|---|
| 삽입 깊이 | 18.29~18.30mm (기준 18~19.5mm) |
| 횡오차 | 1.2~11.4µm (기준 200µm 이하) |
| 자세 오차 | 0.000007~0.000042rad (기준 0.0087rad 이하) |
| 물체 속도 (PhysX 보고, 종료 시) | 최대 0.25mm/s, 0.018rad/s (상대 기준 5mm/s, 0.05rad/s 이하) |
| 금지 접촉 | 모든 case 0N (기준 1N 미만) |
| 파지 접촉력 최대 | 10.05~10.59N (기준 25N 이하) |
| 플러그 손안 기울기 | 모든 case 3.0° 이하 |
| 케이블 바닥 접촉 | 모든 표본에서 유지 |
| 소요 step | 2,554~3,149 (한도 3,600) |

결과를 읽을 때 알아야 할 조건이 있다.

- **시험 커넥터:** Deutsch DT 4핀 대표 치수를 본뜬 강체 형상이다. 핀, 씰, 래치가 없고 실제 부품의 삽입력을 재현하지 않는다. 깊이와 횡오차 기준은 이 형상에 맞춘 값이다.
- **작업대:** 왼쪽 모서리는 두고 오른쪽 모서리를 `y=-1.04m`로 옮겨 폭을 1.45m로 넓혔다. 늘어진 케이블 무게를 탁상 마찰로 버티려면 직선 구간이 필요하기 때문이다.
- **파지력:** 오른손 파지력을 4N에서 10N으로 올렸다. 플러그가 탁상 케이블을 끌 때 손안에서 돌아가지 않게 하기 위해서다.
- **파지 전 끌림:** 케이블이 자리 잡으면서 플러그가 파지 전에 8.4~12.4mm 밀린다. 제어기는 측정 자세로 파지한다.
- **케이블 이탈:** `904e799d`와 `dfb0562a`의 CPU 실행에서는 끝날 때 케이블 대부분이 작업대 앞쪽 모서리로 미끄러져 내려가 있었다. 판정에는 영향이 없었다.
- **eval 노출:** eval 2개는 이전 commit에서 네 번 실행했고 그중 한 번 실패한 뒤 제어를 고쳤다. 이번이 다섯 번째라 9/9는 독립적인 일반화 증거가 아니다.
- **회수 순서:** 두 손이 동시에 집는다. 설계 문서의 순차 회수는 구현하지 않았다.
- **케이블 물성:** 굽힘 강성이 없는 캡슐 사슬이고 실물로 보정하지 않았다.

케이스별 수치와 원인 추적 실험은 [PROGRESS.md](PROGRESS.md)에 있다. 실행 증거는 저장소에 포함하지 않는다.

## 작업 구성

`공급 위치 높이 설정 → 오른손 플러그 회수 → 왼손 어댑터 회수 → 상체·양팔 운반 → 왼손 어댑터 유지 → 오른손 정렬·삽입`

위 순서는 원래 설계한 순차 회수 계획이다. 현재 높이 제어기의 첫 구현은 두 손이 같은 PREGRASP 흐름에서 동시에 접근하고 집는 방식이며, 오른손 플러그를 먼저 든 뒤 왼손 어댑터를 회수하는 순차 동작은 아직 구현하지 않았다.

- 작업대와 조립 목표 높이는 episode 시작 시 정하고 작업 중에는 움직이지 않는다.
- 두 부품은 각각 동적 물체이며, 케이블 반대 끝은 고정하지 않는다.
- 첫 버전은 고정 베이스다. 바퀴 주행은 이번 태스크에 포함하지 않는다.
- 케이블은 강체 캡슐과 수동 구면 관절로 근사한다. 질량·접촉·힘 전달을 검사하며, 굽힘 강성·비틀림·실물 물성 보정은 포함하지 않는다.

## 제어와 선택적 강화학습

높이별 PREGRASP는 충돌 검사를 거친 양팔 자세에 측정 관절값이 도달했는지 먼저 확인한다. 수직 상승 진입 시점의 양쪽 손목 XY와 quaternion은 latch하고, Z 목표는 측정한 물체 pose에서 계산한 안전 높이로 매 step 갱신한다. 따라서 고정 XYZ나 고정 safe Z를 추종하는 제어가 아니다. gate를 벗어나거나 reset하면 latch를 푼다. 측정 clearance에 도달한 후 PREGRASP·CLOSE·CHECK_LIFT·ALIGN의 결합 제어 전체에 raw 목표 포화 boundary-hold active-set을 적용한다. 초기 clearance 자세 이동과 INSERT·ABORT는 적용 범위에서 빠져 있다. 관절 한계에 걸린 축은 경계에 유지하고 남은 축의 reduced Jacobian으로 목표를 다시 푼다. 정렬 오차가 작아지면 nullspace 움직임을 끄고, 자유 축의 DLS primary 변화량만 gain 0.25로 누적하는 bounded raw reference를 사용한다. INSERT는 기존 RJ45 기준 제어 경로와 몸통 hold를 유지한다. 양팔 14축의 0.005rad 제한은 속도 제한이 아니라 현재 측정 각도에서 raw 목표까지의 최대 오프셋이다. 기존 PhysX drive gain·속도·timeout, 접촉 판정과 1N 금지 접촉·25N hard limit은 바꾸지 않았다.

강화학습은 기준 제어가 반복적으로 실패하는 구간과 개선 목표가 확인될 때 선택하는 후속 실험이다. 필요하면 정렬·삽입의 작은 잔차 보정을 학습하고 같은 높이·seed에서 기준 제어와 비교한다. 기존 `rby1-assembly-lab`의 PPO 3/8·무보정 2/8은 이 저장소의 결과로 사용하지 않는다.

## 현재 실행 가능한 도구

| 도구 | 실행 범위 |
|---|---|
| `rby1-cable-plan` | 공급·조립 높이 조합 생성, seed 기반 train/dev/eval 분할, 설정 검사 |
| `physical_cable` | 명시적인 plug 경로와 anchor를 받아 USD 세션 레이어에 물리 링크·관절 작성 |
| `python -m rby1_cable_assembly.smoke` | Isaac 런타임에서 두 계 중 한 케이블 꼬리에만 힘을 가하는 A/B 결합 검사 |
| `python -m rby1_cable_assembly.preview` | 구버전 받침대·0.35m 케이블 장면의 RTX PNG 저장. 현재 기본 장면 미리보기에는 사용하지 않음 |
| `python -m rby1_cable_assembly.baseline` | 구버전 명목 높이·0.35m 케이블 조건에서 케이블 유무를 선택해 실행 |
| `python -m rby1_cable_assembly.height_baseline` | 선택한 공통 작업대 높이에 20자유도 결합 제어, 2m 물리 케이블과 telemetry를 조합해 실행 |
| `python -m rby1_cable_assembly.triage` | height 실행 기록을 RL Triage 입력(`telemetry`·`configuration`·`context`)으로 변환. 실패 기록만 변환하고 성공·무효 기록에는 gate 판정만 남김. 범위는 [검증 기록](docs/TRIAGE-VALIDATION.md) |
| `pytest` | 설정·기하·USD 스키마·분할·CLI·deadline 계약 검사 |

높이 manifest는 **실행 후보 목록**이다. 생성 성공은 IK·충돌·파지·조립 성공을 뜻하지 않는다. A/B smoke도 케이블의 힘 전달 검사이며 로봇 조립 시험이 아니다.

## CPU 설치와 높이 조합 생성

Python 3.11을 사용한다. CPU 도구에는 Isaac 설치가 필요하지 않다.

```bash
cd "$HOME/rby1-cable-assembly-lab"
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest -q
.venv/bin/python -m rby1_cable_assembly \
  --config configs/task.json \
  --output artifacts/layouts-v2.json
```

기본 설정은 공통 작업대 높이 3개와 조립 목표 높이 3개를 조합해 9개 case를 만든다. train 5개·dev 2개·eval 2개로 중복 없이 나눈다. 높이와 위치는 시뮬레이션 설계 가정이며 실제 RB-Y1의 도달 가능 범위로 승인된 값이 아니다. 기존 결과 파일은 덮어쓰지 않는다.

## Isaac 힘 전달 검사

대상 런타임은 Isaac Sim 5.1.0 / Isaac Lab 2.3.0이다. 위 CPU 가상환경에 Isaac을 설치한 것으로 간주하지 않는다. Isaac Lab이 준비된 Python에서 아래 모듈을 실행한다.

```bash
cd "$HOME/rby1-cable-assembly-lab"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m rby1_cable_assembly.smoke \
  --output-dir artifacts/coupling-smoke \
  --device cuda:0
```

매 실행은 새 출력 디렉터리를 사용하며, 기존 디렉터리는 Isaac을 시작하기 전에 거부한다. `--deadline-utc`에는 시간대가 포함된 ISO 8601 시각을 줄 수 있다. 만료된 요청은 Isaac을 시작하기 전에 거부하며, 반복 계산 중에도 시각을 검사한다. 실행 결과는 `report.json`과 `samples.jsonl`에 기록한다. 성공은 종료 코드만으로 판정하지 않고, 새 실행의 `report.json`에서 `passed`와 `physics_coupling_verified_by_smoke`가 모두 `true`인지 확인한다. 보고서가 없으면 성공으로 취급하지 않는다.

## 구버전 장면 미리보기

- 로봇은 Rainbow Robotics의 공식 RB-Y1 USD와 원래 메시·재질을 재사용한다.
- 작업대는 NVIDIA Isaac Sim 5.1의 Seattle Lab Table을 참조한다. 중첩된 메시와 활성 collider가 실제로 로딩됐는지 검사한다.
- 기존 RJ45 플러그·소켓 CAD와 충돌 형상을 재사용하며, 충돌 검사 전용 형상은 화면에서 숨긴다.
- 회색·파란색 높이별 받침과 0.35m 물리 케이블을 두고, 두 방향의 전체 장면을 1920×1080으로 촬영한다.

```bash
cd "$HOME/rby1-cable-assembly-lab"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m rby1_cable_assembly.preview \
  --source-root "$RBY1_FROZEN_SOURCE_ROOT" \
  --scene-config configs/scene.json \
  --output-dir artifacts/scene-preview --headless
```

`RBY1_FROZEN_SOURCE_ROOT`는 기존 프로젝트의 검증된 에셋 폴더를 가리켜야 한다. 필요한 상대경로와 SHA는 `src/rby1_cable_assembly/assets.py`에 고정했다. 원본을 수정하지 않고 새 USD 레이어에서 합성하며, 외부 에셋 바이너리는 저장소에 동봉하지 않는다. NVIDIA 에셋 로딩에는 네트워크 접근이 필요하다.

이 명령은 구버전 받침대 장면만 만든다. 현재 기본 공통 작업대 장면은 `height_baseline`으로 실행한다. 미리보기는 물리 워밍업 후의 정지 장면이며 파지·운반·삽입 제어나 조립 성공의 증거가 아니다. `scene-report.json`에 원본 SHA, 로딩된 형상 수, 카메라, 렌더 SHA와 이 제한을 기록한다.

이 구버전 작업대는 축소한 시뮬레이션 설계다. 원래 탁자 원점이 상면에 있으므로 높이·스케일을 새 레이어에 적용하고, 로딩된 충돌 형상의 world bounds로 바닥·받침 배치를 확인한다.

## 구버전 명목 기준 제어

```bash
cd "$HOME/rby1-cable-assembly-lab"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m rby1_cable_assembly.baseline \
  --source-root "$RBY1_FROZEN_SOURCE_ROOT" \
  --output-dir artifacts/nominal-baseline
```

이 도구는 기존 `rj45-v1`의 기준 제어와 0.35m 케이블 장면에 잔차 입력 0을 준다. 기본값은 물리 케이블이며 `--cable-mode none`으로 케이블 없는 대응 실행을 만들 수 있다. 명목 높이와 원래 train seed의 XY ±80µm reset 교란을 사용한다. 학습이나 체크포인트 로딩은 수행하지 않는다. 케이블 링크 복원은 episode reset에서만 수행하고, 종료 측정은 자동 reset 전에 보존한다.

검증한 paired 조건은 초기 물체 자세, seed 20261026, 잔차 입력 0이 같다. 케이블 없는 실행은 1,347 control step에서 독립 평가 valid=true, success=true로 끝났고 깊이는 0.0123298205m였다. 물리 케이블 실행은 1,490 step에서 valid=true, success=false와 금지 접촉으로 끝났다. 종료 시 오른손 두 번째 손가락의 비표적 접촉이 약 4.485N이었고, 플러그는 초기 받침에서 떨어져 있었다. 한 쌍의 결과만으로 실패 원인을 케이블 전체로 일반화하지 않는다.

## 현재 공통 작업대 case 실행

```bash
cd "$HOME/rby1-cable-assembly-lab"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m rby1_cable_assembly.height_baseline \
  --source-root "$RBY1_FROZEN_SOURCE_ROOT" \
  --layout-config configs/task.json \
  --case-id height-d21d92c7e9b84f96 \
  --output-dir artifacts/height-case
```

위 명령은 저장소 기본 설정을 쓴다. 시험 커넥터 결과를 재현하려면 `tools/brev/packet.py`에 `--task-override @configs/dt_tabletop_override.json`과 `--case-postures configs/dt_case_postures.json`을 주어 실행 패킷을 만든다. 자세 파일은 `tools/design_case_postures.py`가 case 기하와 고정 시드로 계산한다. 영상이 없는 실행은 `--device cpu`가 GPU보다 약 3배 빠르다. 발표 영상은 `--no-video`를 빼고 `--render-every 1 --video-resolution 3840x2160 --video-fps 30`을 주어 만든다. 탁상 발표 영상은 플러그 파지, 어댑터 들기, 삽입 구간을 카메라가 돌면서 가까이 찍는다. 영상 외형과 카메라는 물리에 영향을 주지 않는다.

현재 장면은 플러그와 어댑터를 같은 Seattle Lab Table 상면에 놓는다. 물체 아래에는 별도 받침을 만들지 않는다. 지름 8mm, 길이 2m인 케이블은 작업대 위에 여유 길이를 둔 뒤 모서리 아래로 내려가며, 자유단 일부가 바닥에 놓인다. 초기 링크 간격, 작업대·바닥 높이, 바닥 접촉 꼬리 형상은 CPU 검사에서 통과했다. 중력 아래에서 접촉이 유지되는지와 로봇 동작 중 케이블이 어떻게 움직이는지는 Isaac GPU 실행으로 판정한다.

현재 구현은 두 손이 함께 접근·파지한다. 오른손으로 플러그를 먼저 든 뒤 왼손으로 어댑터를 회수하는 순차 동작은 아직 구현하지 않았다. 조립 위치에는 정적 지지물을 두지 않으며, 왼손이 어댑터를 든 상태에서 연결한다.

게시용 기록은 선택 기능이다. 해상도를 생략하면 1920×1080으로 시작하고, ALIGN 또는 INSERT에서 파지·물체 위치 조건을 충족하면 가까운 구도로 바꾼다. 무광 slate 시각 재질만 적용하며 collider와 물리 재질은 보존한다.

아래 표와 `q-demo-v2.mp4`는 받침대·0.35m 케이블을 사용한 이전 장면의 기록이다. 현재 공통 작업대·2m 케이블 장면의 결과가 아니다. `q-demo-v2.mp4`는 q 실행의 실제 프레임만 사용한 실패 사례 편집본이며, 연결부 확대에는 같은 프레임의 crop을 썼다. 전체 삽입 성공 영상은 없다.

| 이전 장면 높이 조건 | case·제어기 | 확인한 동작 | 독립 평가 결과 |
|---|---|---|---|
| 낮은 조건: 플러그 0.68m, 어댑터 0.72m, 조립 0.90m | `height-ead66448086f5320`, source135 | 접근→양손 파지·리프트→ALIGN→INSERT 진입 | 2,318 step, valid failure, `grasp_lost` |
| 높은 조건: 플러그 0.82m, 어댑터 0.90m, 조립 1.02m | `height-a8d071a0cc5c902f`, source135 | 측정 clearance 도달 후 PREGRASP 수직 상승 진행 | 2,101 step, valid failure, `pregrasp_timeout` |

표의 두 실행은 구버전 27개 후보 중 각 1건이며 성공률로 합산하지 않는다. s와 t는 제어기 버전과 판정 범위가 달라 q·r과 합치지 않는다. 현재 기본 설정의 9개 case 결과는 위 `현재 결과` 절을 따른다. 실행별 수치와 SHA, s runner 판정의 사후 분리 검토는 [출처 기록](docs/provenance.json)에 남겼다.

## 이전 프로젝트와의 관계

| 프로젝트 | 다루는 문제 | 관계 |
|---|---|---|
| [rby1-tray-lab](https://github.com/mmporong/rby1-tray-lab) | MuJoCo에서 바닥 트레이 양손 파지·상체 상승·주행·고위치 안착 | 양팔·상체 협조 운반 경험을 이어간다. 제어 코드를 이식한 상태는 아니다. |
| [rby1-assembly-lab](https://github.com/mmporong/rby1-assembly-lab) | Isaac Sim에서 RJ45 양손 파지·삽입과 잔차 제어 평가 | 별도 실험으로 분리하며, 물리 케이블 도구의 출처를 기록한다. |
| 이 저장소 | 작업 높이 변화와 물리 케이블을 포함한 양손 회수·운반·연결 | 새 물리 조건과 제어 범위로 검증한다. |

태스크·학습 계약은 [docs/task.md](docs/task.md), 가져온 코드와 출처는 [docs/provenance.json](docs/provenance.json)에 정리했다. 로봇·커넥터 CAD, 기존 체크포인트, 원본 실험 자료는 동봉하지 않는다.
