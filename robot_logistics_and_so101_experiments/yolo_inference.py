import cv2
from ultralytics import YOLO

MODEL_PATH = (
    "runs/detect/outputs/train/"
    "yolo26n_cube_v1/weights/best.pt"
)

model = YOLO(MODEL_PATH)

# Front Camera
cap = cv2.VideoCapture(2, cv2.CAP_V4L2)

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    raise RuntimeError("Front Camera 연결 실패")

# 학습 당시 ROI
X1, Y1 = 170, 210
X2, Y2 = 465, 412

colors = {
    "red_cube": (0, 0, 255),
    "blue_cube": (255, 0, 0),
    "purple_cube": (255, 0, 255)
}

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame read failed")
            break

        roi = frame[Y1:Y2, X1:X2].copy()

        # ACT GPU 학습 중이므로 CPU 추론
        result = model.predict(
            source=roi,
            imgsz=320,
            conf=0.5,
            device="cpu",
            verbose=False
        )[0]

        counts = {
            "red_cube": 0,
            "blue_cube": 0,
            "purple_cube": 0
        }

        for box in result.boxes:

            cls_id = int(box.cls.item())
            name = model.names[cls_id]
            confidence = float(box.conf.item())

            if name not in counts:
                continue

            counts[name] += 1

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            # ROI 좌표 → 원본 카메라 좌표
            x1 += X1
            x2 += X1
            y1 += Y1
            y2 += Y1

            color = colors[name]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                f"{name} {confidence:.2f}",
                (x1, max(y1-5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )

        # 작업 영역 표시
        cv2.rectangle(
            frame,
            (X1,Y1),
            (X2,Y2),
            (0,255,0),
            2
        )

        # 색상별 재고 수량 표시
        for i, (name, count) in enumerate(counts.items()):

            cv2.putText(
                frame,
                f"{name}: {count}",
                (10,25+i*25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                colors[name],
                2
            )

        cv2.imshow("YOLO Inventory Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
