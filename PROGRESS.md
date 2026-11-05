# 진행 기록

계획은 [PLAN.md](PLAN.md)에 있다. 조각을 끝낼 때마다 이 문서를 갱신하고 커밋한다.

## 지금 위치

- 기준: 2026-11-05 15:15 UTC, `main`
- 현재 단계: S6 준비, 케이블 오른쪽 경로 검증 (`k1-20261105`)
- 완료: S0, S2-B, S3 (M1), S4 (M2, M3), DT형 커넥터 전환
- M3 공식 결과: `i2-20261105` `valid=true`, `success=true`, 3,541 step, 깊이 18.16mm / 18mm, 횡오차 35µm, 자세 0.00022rad, 금지 접촉 0N, 양손 파지 유지
- 판정 조건: 안정성 속도 입력은 포즈 차분이다(D5, 사용자 승인). 기준값은 그대로이고 PhysX 보고값은 보고서 `runtime_stability_evaluation`에 함께 남는다
- 장비: `rby1-cable-20261105a` (`150ara8yf`). 세션을 끝낼 때 반드시 STOPPED 확인
- 재현: `packet.py --task-override @configs/dt_tabletop_override.json`. `--deadline-utc`는 `+00:00` 표기를 쓴다 (`Z`는 원격 Python 3.10이 읽지 못함)

## 조각 상태

| 조각 | 상태 | 비고 |
|---|---|---|
| S0-1 복제·CPU 환경 | 완료 | 11-05 |
| S0-2 입력 고정·테스트 경로 | 완료 | 11-05, `$HOMEby1-frozen-104721a` |
| S0-3 실행 도구 저장소화 | 완료 | 11-05, `tools/brev/`, 테스트 159개 |
| S1-1 잔액·만료일·과금 확인 | 일부 | 장비 상태만 확인, 잔액·과금은 콘솔 필요. 추정 장부로 진행 |
| S1-2 FAILURE 장비 처리 | 대기 | 사용자 결정 |
| S2 런타임 확보 | 완료 | S2-A 실패, S2-B 성공. 힘 전달 smoke 통과 |
| S3 장면 검증 M1 | 완료 | 케이블 경로·재질 수정 후 통과 |
| S4-1 파지 M2 | 완료 | s3에서 소켓 139mm, 플러그 148mm 리프트, 바닥 접촉 유지 |
| S4-2 INSERT 진입 | 완료 | s3에서 금지 접촉 없이 INSERT 진입 |
| S4-3 삽입 성공 M3 | 완료 | `i2-20261105` `success=true`. 안정성 속도는 포즈 차분(D5) |
| S5 회수 순서 결정 | 대기 | M3 이후 |
| S6 9개 case 평가 M4 | 대기 | |
| S7 잔차 학습 | 선택 | S6 결과에 따라 |
| S8 결과 정리 M5 | 대기 | |

## 결정 대기

| ID | 내용 | 권장 | 필요 시점 |
|---|---|---|---|
| D1 | S2 경로 선택과 과금 시작 승인 | A 1회 시도 → 실패 시 B | S2 시작 전 |
| D2 | `rby1-oracle-crusoe-20261031a` 유지·삭제 | S2-A 결과를 본 뒤 결정 | S2-A 뒤 |
| D3 | `factory-ops-scale-234` 유지·삭제 | 다른 프로젝트 장비라 이 작업에서는 건드리지 않음 | 콘솔 과금 확인 뒤 |
| D4 | 순차 회수 구현 또는 계약 수정 | M3 뒤 판단 | S5 |
| D5 | 안정성 검사의 속도를 PhysX 보고값에서 포즈 차분으로 변경 | 11-05 사용자 승인(A), 기준값 유지 | 완료 |

## Brev 장부

| 시각 | 출처 | 잔액 | 메모 |
|---|---|---:|---|
| 2026-10-31 14:49 UTC | 콘솔 기록 | $101.25 | 10월 표시 합계 $898.73 |
| 2026-11-01 06:52 UTC | 콘솔 기록 | $84.63 | |
| 2026-11-05 | 사용자 보고 | $55 | 콘솔 미대조 |
| 2026-11-05 07:05 UTC | 추정 | 약 $52.7 | $55에서 가동 1시간 17분 × $1.77 차감. 청구액 아님 |
| 2026-11-05 08:56 UTC | 추정 | 약 $49.4 | 가동 3시간 8분 기준. 청구액 아님 |

장비 상태 (2026-11-05 `brev ls`, 조직 `mmporong-3ec75d-5yzu`):

| 장비 | ID | 종류 | 상태 |
|---|---|---|---|
| `rby1-cable-20261105a` | `150ara8yf` | `l40s-48gb.1x` | 05:48 UTC 생성, 현재 작업 장비 |
| `rby1-oracle-crusoe-20261031a` | `pyf1b9s0a` | `l40s-48gb.1x` | FAILURE, UNHEALTHY, shell NOT READY |
| `factory-ops-scale-234` | `fy0i3jtz5` | `gpu-l40s-d.2gpu-64vcpu-384gb` | FAILURE, UNHEALTHY, shell NOT READY |

미확인: 콘솔 잔액, 크레딧 만료일(메모상 10-24 기준 한 달), `FAILURE` 장비의 현재 과금, `pyf1b9s0a`의 원격 파일 상태. 노트북의 자동 정지 예약은 노트북과 함께 사라졌으므로 지금 켜져 있는 예약은 없는 것으로 다룬다.

공개 저장소로 바꾸기 전에 이 절의 잔액과 장비 정보를 지운다.

## 세션 재개 절차

PowerShell:

```powershell
cd "$HOME\rby1-cable-assembly-lab"
git status --short --branch
git log -3 --oneline
.\.venv\Scripts\python.exe -m pytest -q
```

`RBY1_FROZEN_SOURCE_ROOT`가 없으면 노트북 경로를 찾다가 7개가 실패한다. 재개 때는 위 명령 전에 `$env:RBY1_FROZEN_SOURCE_ROOT="$HOMEby1-frozen-104721a"`를 지정한다. 기대값은 159개 통과다.

Brev는 WSL에서 조회한다.

```powershell
wsl.exe -d Ubuntu --exec bash -c '~/.local/bin/brev ls'
```

로그아웃 상태면 `wsl` 터미널에서 `brev login`을 실행한다. 조회는 자유롭지만 `start`, `stop`, `reset`, `delete`, `create`는 계획과 승인을 따른다.

## 자료 위치

| 자료 | 경로 |
|---|---|
| 작업본 | `$HOME\rby1-cable-assembly-lab` |
| 실행 증거 k~t, 패킷, 게시 자료 | `E:\LaptopBackup_20261104\03_데이터셋_실험결과\rby1-cable-assembly-evidence-20261102` |
| 노트북 미추적 자료 | `E:\LaptopBackup_20261104\03_데이터셋_실험결과\프로젝트_로컬파일\rby1-cable-assembly-lab` |
| 고정 에셋 원본 | `E:\LaptopBackup_20261104\03_데이터셋_실험결과\프로젝트_로컬파일\rby1-assembly-lab\assets` |
| 고정 입력 root | `$HOMEby1-frozen-104721a` (`rby1-assembly-lab@104721a` + 백업 `assets/`) |
| 실행 도구 | `tools/brev/` (`guard.py`, `packet.py`, `remote.py`는 WSL에서 실행) |
| 이전 패킷 | 위 실행 증거의 `tabletop-floor-20261102a\packet-v2`. 새 실행은 `packet.py`로 만든다 |
| Isaac 설치 절차 | `rby1-assembly-lab@104721a`의 `docs/brev-run.md` |

E: 드라이브의 자료는 유일 사본일 수 있으니 읽기 전용으로 쓴다.

## 작업 기록

### 2026-11-05 다른 노트북에서 이어받기

- 복제: `$HOME\rby1-cable-assembly-lab`에 `core.autocrlf=false`, `core.eol=lf`로 복제. Windows 기본 설정의 CRLF 변환은 파일 SHA를 바꿔 패킷 검증을 깨뜨린다.
- 커밋 대조: `main`은 852608c. 노트북 복원 기록에서도 이 저장소의 미반영 패치는 없었다. `packet-v2`의 소스·설정 16개가 작업본과 SHA 일치.
- 테스트: Windows Python 3.11.15에서 141개 통과, 7개 실패. 실패 7개는 테스트에 박힌 `/opt/homedata/...` 경로 때문이었다. 임시 폴더에서 `rby1-assembly-lab@104721a`에 백업 `assets/`를 얹고 경로만 바꾸면 148개 통과.
- 에셋: 고정 파일 4개의 SHA가 백업과 일치. 코드는 `src/rby1_assembly`, `configs/assets.json`, `configs/tasks/rj45-v1.json`, `configs/runtime.json`도 함께 요구하며 모두 `104721a`에 있다.
- 로컬 환경: RTX 3060 12GB, 드라이버 610.62. Isaac Sim 4.5.0, Lab 2.1.1이라 대상 런타임 5.1.0, 2.3.0과 다르다. WSL에는 Brev CLI v0.6.335와 systemd가 있고 Python 3.11은 없다.
- Brev: CLI 로그인 후 위 장비 상태 확인. Chrome 확장이 연결되지 않아 콘솔 잔액은 읽지 못했다. `pyf1b9s0a`는 11-02 마지막 기록과 같은 `FAILURE`다.

### 2026-11-05 S0 완료

- S0-2: 고정 입력 root를 만들고 테스트 경로를 `RBY1_FROZEN_SOURCE_ROOT`로 교체. 148개 통과.
- S0-3: 일회용 스크립트를 `tools/brev/`로 정리. 기존 업로더의 파일 수 18개 고정과 `/home/lim` 경로를 없앴다. 테스트 11개 추가, 합계 159개 통과.
- 정지 예약 통합 시험: WSL 실제 systemd 타이머가 가짜 `brev`에 대해 `ls → stop -- 이름 → ls` 순서로 호출하고 `STOPPED`를 확인했다. 같은 유닛 중복 예약은 거부됐다.
- 예산 문서(`rby1-assembly-lab` `docs/brev-run.md`)에 크레딧 사용 기간이 2026-11-25 이전으로 적혀 있다. 실제 만료일은 콘솔 미확인.

### 2026-11-05 S2·S3 완료

- S2-A: `pyf1b9s0a`에 `brev start` 1회, `Internal Server Error`. 재시도하지 않았다.
- S2-B: 새 Crusoe L40S 생성 3분, 드라이버 R580 갱신 4분, Isaac 설치 5분. `tools/brev/setup_runtime.sh`로 재현한다. 런타임 root는 `/home/ubuntu/workspace/rby1-runtime`.
- smoke: `passed=true`, `physics_coupling_verified_by_smoke=true`, anchor 오차 1.6e-8m. 물리 검사는 약 10초에 끝났지만 `simulation_app.close()`가 멈춰 600초 제한에 걸렸다. 러너가 결과 기록 45초 뒤 프로세스를 정리하도록 고쳤다.
- S3 첫 실행: 시작 0.8초 안에 케이블이 플러그를 바닥으로 끌어내렸고, 제어기가 바닥의 플러그를 쫓다 `link_torso_5` 금지 접촉 26.5N으로 끝났다.
- 원인 판별 (실행당 약 50초):

| 시험 | 결과 | 판단 |
|---|---|---|
| 정지마찰 유효값 1.9까지 증가 | 동일하게 추락 | 마찰계수만의 문제 아님 |
| 선형·각 감쇠 추가 | 동일 | 기각 |
| 수직 구간을 평형 자세로 변경 | 동일 | 기각, 개선으로 유지 |
| 케이블 위치력 반복 24 → 192 | 관절 오차 0.3mm → 0.01mm, 낙하 동일 | 기각 |
| 머리핀 경로 + 마찰 20 | 지연 후 추락 | 접힌 경로가 원인 |
| 일직선 경로 + 기본 재질 | 8cm 밀림 | 경로 효과 확인 |
| 일직선 경로 + 마찰 1.2/1.0 | 5초간 이동 0 | 채택 |

- 케이블-작업대 접촉력 측정 결과 내부 침투 링크는 0개였다. 머리핀의 짧은 자유 구간이 채찍처럼 가속되며 나머지를 끌어냈다.
- 채택 설정: `table_route=far_edge`(반대쪽 +X 모서리로 낙하), 케이블 마찰 1.2/1.0. 2m·지름 8mm·자유단·바닥 접촉·받침 없음 조건은 유지. 마찰은 고무 피복을 가정한 미보정 값이다.
- 높은 작업대(0.82m) 15초 확인: 플러그 이동 5mm에서 수렴.
- M1 재실행(`s3b-scene-20261105a`): 전 표본 362개에서 바닥 접촉, 플러그는 작업대 유지, 렌더에서 케이블·바닥 접촉 식별 가능.
- 남은 판정: 리프트 후 바닥 접촉 유지는 M2에서 확인한다.
- 조작 주의: Git Bash에서 `packet.py`를 실행하면 `/home/ubuntu` 인자가 Windows 경로로 바뀐다. PowerShell에서 실행한다.

### 2026-11-05 S4 진행

원인 판별 순서:

| 현상 | 판별 | 조치 |
|---|---|---|
| 오른손이 플러그에서 10cm 빗나감 | 관절 한계가 아니라 플러그가 23° 회전. 손은 정확히 추종 | 케이블 마찰 2.0/1.8, 선형 감쇠 0.3, 각 감쇠 3.0 |
| 금지 접촉 32N | 기존 45° 파지는 손가락이 작업대를 18mm 파고드는 형상. 구버전 픽업 받침 전제 | 오른손 수직 파지, 왼손 20° 기울임 |
| 리프트 불가 | 정렬 선호 자세가 널스페이스를 소모해 `common_scale` 0.03 | 정렬 자세는 ALIGN부터, 널스페이스 제한은 CHECK_LIFT부터 |
| 손이 7cm 넘어감 | 접근 중 제한하면 몸통이 숙여지기 전에 팔이 뻗음 | 접근 구간은 제한 해제 |
| 깊이 11mm에서 금지 접촉 | 파지 때 플러그 27° 회전, 손 22.7° 비틀림, 손가락 r1이 소켓에 2.12N | 진행 중: 좌우 중심 오차 제거 |

- 오프라인 도구: `tools/kinematics.py`는 USD에서 FK를 만들고 실측과 1mm 이내로 일치했다. 경계 최적화로 파지·정렬 자세를 구한다.
- 새 파지(오프라인 IK): 높이 3종에서 파지·정렬 오차 0.2mm 이하, 관절 여유 0.08rad, `torso_1` 0.93 이하.
- 현재 튜닝: 오른손 파지 위치 (0, -0.019, 0.0303), 왼손 (0, 0.0215, 0.028)과 X축 -20°, `nullspace_gain` 0.3, `preferred_error_limit_rad` 0.008.
- 3개 병렬은 8 vCPU에서 크게 느려져 시간 제한에 걸렸다. 동시 실행은 2개까지로 한다.
- 병렬 실행에서 먼저 끝난 쪽은 GPU 사용 중이라 회수가 실패할 수 있다. 끝난 뒤 `remote.py fetch`를 다시 실행한다.
- 커넥터 전환 검토: Deutsch DT형 또는 Han 3A급 외형. RJ45 M3 결과를 보고 결정한다.

### 2026-11-05 DT형 전환과 체결

- 사용자 결정으로 RJ45에서 자동차 밀봉 커넥터 형태(Deutsch DT 4핀 대표 치수)로 전환했다. 핀, 씰, 래치는 없다. `tools/make_dt_connector.py`가 `configs/connector_dt_*.usda`를 만든다.
- 고정 RJ45 자산의 해시 검증은 유지하고, 스폰 경로·프레임·깊이 기준만 덮어쓴다. 기준은 깊이 18mm, 최대 19.5mm, 횡오차 0.2mm이고 25N, 1N, 자세 0.5°, 유지 0.4초는 그대로다.
- RJ45 비교: t1은 진입 기준 0.4mm로 시간 초과, t2는 x 보정 뒤 파지 상실. 손 위치 정상 오차 약 1mm에서 RJ45는 파지가 불안정했다.
- DT 결과: 파지 시 회전 0.07°. d1은 시간 초과 깊이 14.71mm, d2는 16mm대, f1은 18.30mm.
- 삽입 제한 시간을 60초로 늘리고, 정렬 구간 널스페이스 제한을 0.015로 올려 `right_arm_1`, `right_arm_5` 한계로 인한 감속을 줄였다.
- 공식 판정 불통과 원인: f1 플러그 보고 각속도 0.66rad/s, 포즈 차분 0.0008rad/s. g1에서 커넥터 속도 반복을 8회로 올려도 동일해 그 가설은 기각했다.
- 잔차는 높이 결합 제어 실행에 공통이다(구버전 o 10.4, s3 15.6, f1 0.66rad/s). 구버전 명목 실행은 0.017rad/s다. 근본 원인은 미확인이다.
- 영상: `.omx/evidence/f1-20261105/results/height/video/rollout.mp4`

### 2026-11-05 M3 공식 성공과 PhysX 잔차 조사

- 사용자 승인으로 안정성 검사의 입력을 물리 step 간 포즈 차분으로 바꿨다. 고정 평가식과 기준값은 수정하지 않았고 런타임에 입력만 교체한다(`stability_source.py`). 기본값은 기존 동작이다.
- `i2-20261105`: 공식 성공. 마지막 표본 포즈 차분 0.24mm/s, 0.0042rad/s, 깊이 도달 구간 최대 0.63mm/s, 0.0087rad/s. 같은 시점 PhysX 보고값은 10.9mm/s, 0.88rad/s로, 이전 입력이면 불통과다.
- `j2-20261105`: `max_velocity_iteration_count=1`로 장면 전체를 제한해도 PhysX 잔차 0.90rad/s로 동일, 공식 성공도 동일. 8회로 올린 g1과 합쳐 velocity iteration 가설을 기각했다.
- PhysX 이슈 #543(GPU TGS velocity iteration 임펄스 누락)은 구버전 26강체 실행의 잔차를 설명하지 못하고, 우회책 j2에서도 변화가 없어 원인이 아니다.
- 잔차의 근본 원인은 미확인이다. 문서에는 파지 강체의 정지 상태 잔류 속도를 직접 설명하는 내용이 없다. 관절 구동 문서의 보고 속도 불일치 설명을 강체에 적용하는 것은 추론이다.
- 장비 재시작: `brev start`가 표준 입력 연결 상태로 멈췄다. `timeout`과 `< /dev/null`을 붙이면 약 30초에 완료됐다.
