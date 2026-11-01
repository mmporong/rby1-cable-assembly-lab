# RB-Y1 Cable Assembly Lab

높이가 다른 공급 위치에서 케이블이 붙은 플러그와 어댑터를 양손으로 회수하고, 상체 자세를 조정해 한곳으로 모아 연결하는 Isaac Sim 실험 프로젝트다.

현재 저장소에는 **높이 조합 생성·분할 도구와 물리 케이블 모델, Isaac 힘 전달 검사 도구**가 들어 있다. 전체 RB-Y1 환경과 PPO 학습기는 후속 구현 범위다. 이 저장소에는 높이 적응 정책이나 조립 성공률 결과가 아직 없다.

## 작업 구성

`공급 위치 높이 설정 → 오른손 플러그 회수 → 왼손 어댑터 회수 → 상체·양팔 운반 → 왼손 어댑터 유지 → 오른손 정렬·삽입`

- 높이는 episode 시작 시 정하고, 작업 중 받침은 움직이지 않는다.
- 두 부품은 각각 동적 물체이며, 케이블 반대 끝은 고정하지 않는다.
- 첫 버전은 고정 베이스다. 바퀴 주행은 이번 태스크에 포함하지 않는다.
- 케이블은 강체 캡슐과 수동 구면 관절로 근사한다. 질량·접촉·힘 전달을 검사하며, 굽힘 강성·비틀림·실물 물성 보정은 포함하지 않는다.

## 강화학습의 역할

**회수·운반·상체 높이 조정은 기준 제어**, **PPO는 ALIGN/INSERT 단계에서 오른손 플러그 팁의 6차원 자세 잔차 보정**을 맡도록 설계한다. 왼손 어댑터 안정화도 기준 제어가 담당한다.

따라서 전신 동작 전체를 학습하는 프로젝트가 아니다. 기준 제어와 무보정 조건을 먼저 검증하고, 같은 높이·seed에서 잔차 PPO를 비교한다. 기존 `rby1-assembly-lab`의 PPO 3/8·무보정 2/8은 이 저장소의 결과로 사용하지 않는다.

## 현재 실행 가능한 도구

| 도구 | 실행 범위 |
|---|---|
| `rby1-cable-plan` | 공급·조립 높이 조합 생성, seed 기반 train/dev/eval 분할, 설정 검사 |
| `physical_cable` | 명시적인 plug 경로와 anchor를 받아 USD 세션 레이어에 물리 링크·관절 작성 |
| `python -m rby1_cable_assembly.smoke` | Isaac 런타임에서 두 계 중 한 케이블 꼬리에만 힘을 가하는 A/B 결합 검사 |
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

매 실행은 새 출력 디렉터리를 사용하며, 기존 디렉터리는 Isaac을 시작하기 전에 거부한다. `--deadline-utc`에는 시간대가 포함된 ISO 8601 시각을 줄 수 있다. 만료된 요청은 Isaac을 시작하기 전에 거부하며, 반복 계산 중에도 시각을 검사한다. 실행 결과는 `report.json`과 `samples.jsonl`에 기록한다. 성공은 종료 코드만으로 판정하지 않고, 새 실행의 `report.json`에서 `passed`와 `physics_coupling_verified_by_smoke`가 모두 `true`인지 확인한다. 보고서가 없으면 성공으로 취급하지 않는다. 이 검사는 아직 이 새 저장소에서 실행하지 않았다.

## 이전 프로젝트와의 관계

| 프로젝트 | 다루는 문제 | 관계 |
|---|---|---|
| [rby1-tray-lab](https://github.com/mmporong/rby1-tray-lab) | MuJoCo에서 바닥 트레이 양손 파지·상체 상승·주행·고위치 안착 | 양팔·상체 협조 운반 경험을 이어간다. 제어 코드를 이식한 상태는 아니다. |
| [rby1-assembly-lab](https://github.com/mmporong/rby1-assembly-lab) | Isaac Sim에서 RJ45 양손 파지·삽입과 잔차 제어 평가 | 별도 실험으로 분리하며, 물리 케이블 도구의 출처를 기록한다. |
| 이 저장소 | 작업 높이 변화와 물리 케이블을 포함한 양손 회수·운반·연결 | 새 물리 조건과 제어 범위로 검증한다. |

태스크·학습 계약은 [docs/task.md](docs/task.md), 가져온 코드와 출처는 [docs/provenance.json](docs/provenance.json)에 정리했다. 로봇·커넥터 CAD, 기존 체크포인트, 원본 실험 자료는 동봉하지 않는다.
