# RB-Y1 Cable Assembly Lab

높이가 다른 공급 위치에서 케이블이 붙은 플러그와 어댑터를 양손으로 회수하고, 상체 자세를 조정해 한곳으로 모아 연결하는 Isaac Sim 실험 프로젝트다.

물리 케이블의 Isaac 힘 전달 A/B 검사, 공식 에셋을 사용한 RTX 장면 미리보기, 명목 높이에서 케이블 유무를 맞춘 paired 실행까지 마쳤다. 같은 초기 물체 자세와 seed에서 케이블 없는 실행은 삽입에 성공했고, 물리 케이블 실행은 플러그가 받침에서 떨어진 뒤 금지 접촉으로 끝났다. 이 결과는 한 paired 조건의 관찰이며 성공률이나 케이블의 일반 효과를 뜻하지 않는다. 높이 변화 전체 태스크 검증은 남아 있다.

## 작업 구성

`공급 위치 높이 설정 → 오른손 플러그 회수 → 왼손 어댑터 회수 → 상체·양팔 운반 → 왼손 어댑터 유지 → 오른손 정렬·삽입`

위 순서는 원래 설계한 순차 회수 계획이다. 현재 높이 제어기의 첫 구현은 두 손이 같은 PREGRASP 흐름에서 동시에 접근하고 집는 방식이며, 오른손 플러그를 먼저 든 뒤 왼손 어댑터를 회수하는 순차 동작은 아직 구현하지 않았다.

- 높이는 episode 시작 시 정하고, 작업 중 받침은 움직이지 않는다.
- 두 부품은 각각 동적 물체이며, 케이블 반대 끝은 고정하지 않는다.
- 첫 버전은 고정 베이스다. 바퀴 주행은 이번 태스크에 포함하지 않는다.
- 케이블은 강체 캡슐과 수동 구면 관절로 근사한다. 질량·접촉·힘 전달을 검사하며, 굽힘 강성·비틀림·실물 물성 보정은 포함하지 않는다.

## 제어와 선택적 강화학습

높이별 PREGRASP는 충돌 검사를 거친 양팔 자세에 측정 관절값이 도달했는지 먼저 확인한다. 이어 양손을 수직으로 올린 뒤, 몸통 6축과 양팔 14축을 함께 푸는 결합 DLS 제어기로 공급 위치에 접근한다. 바깥쪽 관절 한계에 걸린 축은 reduced Jacobian 풀이에서 제외하고 나머지 축으로 목표를 다시 푼다. ALIGN에서는 raw 목표가 끝 관절각에 닿은 축을 경계에 유지한 채, 남은 축의 reduced Jacobian을 다시 계산한다. 경계에 고정한 축의 측정 움직임은 0으로 보고, 그 축의 가상 움직임을 남은 task 오차에서 빼지 않는다. 정렬 오차가 작아지면 nullspace 움직임을 끄고, 자유 축의 DLS primary 변화량만 gain 0.25로 누적하는 bounded raw reference를 사용한다. 포화 축은 누적에서 제외하며, phase·retry·gate 상태가 바뀌면 reference를 다시 초기화한다. 물리 한계와 중력 보정 후 여유 범위에서 clamp해 windup을 막는다. INSERT는 기존 RJ45 기준 제어 경로와 몸통 hold를 유지한다. 0.005rad 명령 변화 상한, 기존 PhysX drive gain·속도·timeout, source clearance step 0.04rad, 접촉 판정과 1N 금지 접촉·25N hard limit은 바꾸지 않았다.

강화학습은 기준 제어가 반복적으로 실패하는 구간과 개선 목표가 확인될 때 선택하는 후속 실험이다. 필요하면 정렬·삽입의 작은 잔차 보정을 학습하고 같은 높이·seed에서 기준 제어와 비교한다. 기존 `rby1-assembly-lab`의 PPO 3/8·무보정 2/8은 이 저장소의 결과로 사용하지 않는다.

## 현재 실행 가능한 도구

| 도구 | 실행 범위 |
|---|---|
| `rby1-cable-plan` | 공급·조립 높이 조합 생성, seed 기반 train/dev/eval 분할, 설정 검사 |
| `physical_cable` | 명시적인 plug 경로와 anchor를 받아 USD 세션 레이어에 물리 링크·관절 작성 |
| `python -m rby1_cable_assembly.smoke` | Isaac 런타임에서 두 계 중 한 케이블 꼬리에만 힘을 가하는 A/B 결합 검사 |
| `python -m rby1_cable_assembly.preview` | 공식 RB-Y1·NVIDIA 작업대·CAD 부품·물리 케이블을 합성하고 두 시점의 RTX PNG 저장 |
| `python -m rby1_cable_assembly.baseline` | 기존 명목 높이에서 물리 케이블 유무를 선택해 단일 train seed로 실행 |
| `python -m rby1_cable_assembly.height_baseline` | 선택한 높이 case에 20자유도 결합 제어, 높이별 받침, 물리 케이블과 telemetry를 조합해 실행 |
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
  --output artifacts/layouts-v1.json
```

기본 설정은 공급 위치 두 곳과 조립 목표에 각각 세 높이를 두어 27개 조합을 만든다. 이를 train 15개·dev 6개·eval 6개로 중복 없이 나눈다. 높이와 위치는 시뮬레이션 설계 가정이며 실제 RB-Y1의 도달 가능 범위로 승인된 값이 아니다. 기존 결과 파일은 덮어쓰지 않는다.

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

## 에셋과 장면 미리보기

- 로봇은 Rainbow Robotics의 공식 RB-Y1 USD와 원래 메시·재질을 재사용한다.
- 작업대는 NVIDIA Isaac Sim 5.1의 Seattle Lab Table을 참조한다. 중첩된 메시와 활성 collider가 실제로 로딩됐는지 검사한다.
- 기존 RJ45 플러그·소켓 CAD와 충돌 형상을 재사용하며, 충돌 검사 전용 형상은 화면에서 숨긴다.
- 회색·파란색 높이별 받침과 주황색 물리 케이블을 두고, 두 방향의 전체 장면을 1920×1080으로 촬영한다.

```bash
cd "$HOME/rby1-cable-assembly-lab"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m rby1_cable_assembly.preview \
  --source-root "$RBY1_FROZEN_SOURCE_ROOT" \
  --scene-config configs/scene.json \
  --output-dir artifacts/scene-preview --headless
```

`RBY1_FROZEN_SOURCE_ROOT`는 기존 프로젝트의 검증된 에셋 폴더를 가리켜야 한다. 필요한 상대경로와 SHA는 `src/rby1_cable_assembly/assets.py`에 고정했다. 원본을 수정하지 않고 새 USD 레이어에서 합성하며, 외부 에셋 바이너리는 저장소에 동봉하지 않는다. NVIDIA 에셋 로딩에는 네트워크 접근이 필요하다.

미리보기는 물리 워밍업 후의 정지 장면이다. 파지·운반·삽입 제어를 실행한 영상이나 조립 성공 증거로 사용하지 않는다. `scene-report.json`에 원본 SHA, 로딩된 형상 수, 카메라, 렌더 SHA와 이 제한을 기록한다.

작업대는 축소한 시뮬레이션 설계다. 원래 탁자 원점이 상면에 있으므로 높이·스케일을 새 레이어에 적용하고, 실제 로딩된 충돌 형상의 world bounds로 바닥·받침 배치를 확인한다.

## 물리 케이블을 붙인 명목 기준 제어

```bash
cd "$HOME/rby1-cable-assembly-lab"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m rby1_cable_assembly.baseline \
  --source-root "$RBY1_FROZEN_SOURCE_ROOT" \
  --output-dir artifacts/nominal-baseline
```

이 도구는 기존 `rj45-v1`의 기준 제어에 잔차 입력 0을 준다. 기본값은 물리 케이블이며 `--cable-mode none`으로 케이블 없는 대응 실행을 만들 수 있다. 명목 높이와 원래 train seed의 XY ±80µm reset 교란을 사용한다. 학습이나 체크포인트 로딩은 수행하지 않는다. 케이블 링크 복원은 episode reset에서만 수행하고, 종료 측정은 자동 reset 전에 보존한다.

검증한 paired 조건은 초기 물체 자세, seed 20261026, 잔차 입력 0이 같다. 케이블 없는 실행은 1,347 control step에서 독립 평가 valid=true, success=true로 끝났고 깊이는 0.0123298205m였다. 물리 케이블 실행은 1,490 step에서 valid=true, success=false와 금지 접촉으로 끝났다. 종료 시 오른손 두 번째 손가락의 비표적 접촉이 약 4.485N이었고, 플러그는 초기 받침에서 떨어져 있었다. 한 쌍의 결과만으로 실패 원인을 케이블 전체로 일반화하지 않는다.

## 높이 case 실행 상태

```bash
cd "$HOME/rby1-cable-assembly-lab"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m rby1_cable_assembly.height_baseline \
  --source-root "$RBY1_FROZEN_SOURCE_ROOT" \
  --layout-config configs/task.json \
  --case-id height-ead66448086f5320 \
  --output-dir artifacts/height-case
```

게시용 영상이 필요하면 `--record-video --video-presentation`을 함께 준다. 해상도를 생략하면 기본 1920×1080으로 기록하며, +X 방향의 전체 장면에서 시작해 ALIGN 또는 INSERT에서 양손 파지와 물체 위치 조건이 3회 연속 확인되면 가까운 구도로 바꾼다. 바닥은 collider와 물리 재질을 보존한 채 무광 slate 시각 재질만 적용한다. 종료 프레임은 자동 reset 전에 남기도록 구현했다. 실제 GPU 실행의 960×540 첫 프레임에서 slate 바닥과 grid 제거는 확인했지만, 최종 1920×1080 출력, 가까운 구도 전환, 팔 가림과 종료 프레임은 아직 검증하지 않았다.

높이별 장면은 플러그 받침, 어댑터 rail, 케이블 tray와 가이드의 받침 9개가 작업대 경계에서 9mm 이상 안쪽에 있는지 runtime gate로 검사한다. 작업대의 runtime local scale은 `(0.9, 0.65, 0.4)`이며, 공식 에셋 루트의 90도 회전을 반영한 world Y 경계는 ±0.4095m, world X 앞 경계는 0.377535m다. 케이블의 첫 6개 링크는 -Y로 곧게 빼고 이후 자유단을 +X 방향 tray로 돌린다. 조립 위치는 정적 rail이 없는 공중 목표이며, 파지한 어댑터를 왼손이 유지하는 조건이다.

공중 조립 장면으로 바꾼 단일 높이 case에서도 양손은 공급 위치 위까지 접근했지만 `link_torso_1`과 작업대의 금지 접촉으로 종료됐다. 이 결과를 바탕으로 `torso_1` 작업공간 상한을 0.94rad로 두었다. 이 값은 공식 RB-Y1의 `torso_0/1` FK, `link_torso_1` 캡슐과 작업대 AABB만 계산한 시뮬레이션 제어값이다. 실물 관절의 hard limit이나 다른 링크까지 포함한 충돌 안전을 뜻하지 않는다.

작업공간 상한·중력 보정 예약·관절 active-set은 GPU에서 실행됐지만, 처음 실행은 케이블 가이드와 오른손 손가락이 닿아 파지 증거를 남기지 못했다. 가이드 배치를 고친 뒤에는 양손 접촉과 리프트가 확인됐고 금지 접촉 peak는 0N이었다. raw 목표 포화 처리와 고정 축 계산을 차례로 고친 실행도 양손 파지를 유지한 채 ALIGN까지 갔지만 retry limit으로 끝났다. 정렬 근처의 nullspace 움직임과 모든 제어축의 raw 범위를 제한한 n 실행도 2,821 step에서 `grasp_both=true`, 금지 접촉 peak 0N을 유지했으나 retry limit으로 종료됐다. bounded persistent raw reference를 넣은 o 실행은 GPU에서 진행 중이며 결과는 아직 확정되지 않았다. 정렬·삽입 성공으로 판단한 실행은 없다. 수치와 실행별 SHA는 [출처 기록](docs/provenance.json)에 있다.

## 이전 프로젝트와의 관계

| 프로젝트 | 다루는 문제 | 관계 |
|---|---|---|
| [rby1-tray-lab](https://github.com/mmporong/rby1-tray-lab) | MuJoCo에서 바닥 트레이 양손 파지·상체 상승·주행·고위치 안착 | 양팔·상체 협조 운반 경험을 이어간다. 제어 코드를 이식한 상태는 아니다. |
| [rby1-assembly-lab](https://github.com/mmporong/rby1-assembly-lab) | Isaac Sim에서 RJ45 양손 파지·삽입과 잔차 제어 평가 | 별도 실험으로 분리하며, 물리 케이블 도구의 출처를 기록한다. |
| 이 저장소 | 작업 높이 변화와 물리 케이블을 포함한 양손 회수·운반·연결 | 새 물리 조건과 제어 범위로 검증한다. |

태스크·학습 계약은 [docs/task.md](docs/task.md), 가져온 코드와 출처는 [docs/provenance.json](docs/provenance.json)에 정리했다. 로봇·커넥터 CAD, 기존 체크포인트, 원본 실험 자료는 동봉하지 않는다.
