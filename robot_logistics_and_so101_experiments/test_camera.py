import cv2

from lerobot.cameras.opencv import (
    OpenCVCamera,
    OpenCVCameraConfig,
)

cameras = {}

try:
    for index in [0, 2]:
        config = OpenCVCameraConfig(
            index_or_path=index,
            width=640,
            height=480,
            fps=30,
            fourcc="MJPG",
        )

        camera = OpenCVCamera(config)
        cameras[index] = camera
        camera.connect()

        print(f"Camera {index} connected")

    for _ in range(120):
        for index, camera in cameras.items():
            frame = camera.async_read(timeout_ms=1000)

    for index, camera in cameras.items():
        frame = camera.async_read(timeout_ms=1000)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        cv2.imwrite(f"camera_{index}.png", frame)

        print(f"Camera {index}: {frame.shape}")

finally:
    for camera in cameras.values():
        if camera.is_connected:
            camera.disconnect()
