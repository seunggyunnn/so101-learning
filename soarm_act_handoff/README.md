# SO-101 ACT Pick & Place 실행 패키지

빨간색 ACT 60,000 Step, 파란색 ACT 30,000 Step 모델과 최신 adaptive 추론 코드, 홈 복귀 및 그리퍼 제어 모듈을 포함합니다.

## 환경 설치

ZIP을 풀고 `soarm_act_handoff` 디렉터리에서 실행합니다. 기존 환경은 Python 3.10, LeRobot 0.4.4 기반입니다. NVIDIA CUDA 사용이 가능한 환경에서 실행하세요.

```bash
uv sync --locked --python 3.10
```

## 하드웨어 연결

두 실행 파일은 `/dev/ttyACM1` 포트, `my_follower_arm` ID, Front 카메라 인덱스 2, Wrist 카메라 인덱스 0, 640×480, 30 FPS로 구성되어 있습니다. 환경에 따라 포트와 카메라 인덱스를 확인하고 수정하세요.

`calibration_backup/my_follower_arm_20261221.json`은 원래 학습에 사용한 팔로워 암의 백업입니다. 동일한 물리적 로봇을 사용할 때 해당 캘리브레이션을 확인하고, 다른 로봇일 경우 그 로봇에 맞게 캘리브레이션하세요. 기존 파일을 무조건 덮어쓰지 마세요.

```bash
uv run python check_follower_bus.py --rounds 1 --compare-calibration
```

## 실행

먼저 실제 행동 명령을 보내지 않는 Dry-run으로 입력 및 예측값을 확인합니다.

```bash
uv run python act_blue_zone_v2_30000_adaptive.py
uv run python act_red_zone_v3_60000_adaptive.py
```

작업 영역과 홈 복귀 경로를 확인한 후 원하는 색상 하나를 실행합니다.

```bash
uv run python act_blue_zone_v2_30000_adaptive.py --move --hardware-checked --auto-home --duration 30 --release-grace 10
uv run python act_red_zone_v3_60000_adaptive.py --move --hardware-checked --auto-home --duration 30 --release-grace 10
```

ACT Action Steps는 100이며 팔 관절 목표 이동 제한은 10도, 홈 복귀 제한은 5도입니다. 파지와 놓기 및 기록된 복귀 경로가 확인되면 자동으로 홈으로 돌아갑니다. 최대 10초의 놓기 대기 시간을 추가로 허용합니다. 안전 오류나 Ctrl+C가 발생하면 실행을 중단합니다. 실제 기구 배치 및 파지 상태에 따른 동작 검증은 필요합니다.

## 파일 구성

- `act_blue_zone_v2_30000_adaptive.py`, `act_red_zone_v3_60000_adaptive.py`: 모델별 실행 진입점
- `act_home.py`, `act_gripper.py`, `act_return.py`, `act_return_paths.json`: 자동 홈 복귀, 파지 제어, 기록된 복귀 경로
- `check_follower_bus.py`: 모터 및 캘리브레이션 읽기 전용 검사
- `models/`: ACT 가중치, 모델 및 전후처리 설정
- `pyproject.toml`, `uv.lock`: 의존성 환경 설정
- `calibration_backup/`: 원본 팔로워 암의 저장된 캘리브레이션 백업

학습 데이터셋은 현재 추론 실행에 필요하지 않습니다. 복귀 경로는 `act_return_paths.json`에 포함되어 있습니다.
