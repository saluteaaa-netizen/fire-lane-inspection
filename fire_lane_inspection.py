from pathlib import Path
import time

import cv2
import gradio as gr
from ultralytics import YOLO


# 1. 加载已报道的开源模型
MODEL_NAME = "yolo11n.pt"
model = YOLO(MODEL_NAME)

# COCO 类别编号：person=0, bicycle=1, car=2, motorcycle=4
CLS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    4: "motorcycle",
}
VEHICLE_CLASSES = {1, 2, 4}

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def analyze_video(video_path, conf_thres, dwell_sec, roi_x1, roi_y1, roi_x2, roi_y2):
    """
    原创应用逻辑：
    对上传视频进行目标检测和跟踪，当车辆目标进入设定区域并持续停留超过阈值时，输出告警。
    """
    # 保证ROI坐标合法
    roi_x1, roi_x2 = sorted([float(roi_x1), float(roi_x2)])
    roi_y1, roi_y2 = sorted([float(roi_y1), float(roi_y2)])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise gr.Error("无法读取视频，请重新上传。")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if raw_w <= 0 or raw_h <= 0:
        raise gr.Error("视频尺寸异常，请更换视频文件。")

    # 部分编码要求宽高为偶数
    w = raw_w - (raw_w % 2)
    h = raw_h - (raw_h % 2)

    stamp = str(int(time.time()))
    out_video_path = str(OUTPUT_DIR / f"annotated_{stamp}.mp4")
    out_csv_path = str(OUTPUT_DIR / f"alerts_{stamp}.csv")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (w, h))

    # track_id -> 状态
    states = {}
    events = []

    # 使用 Ultralytics 内置 ByteTrack 配置进行多目标跟踪
    results = model.track(
        source=str(video_path),
        stream=True,
        tracker="bytetrack.yaml",
        classes=list(CLS_NAMES.keys()),
        conf=float(conf_thres),
        iou=0.45,
        imgsz=640,
        persist=True,
    )

    frame_count = 0

    for frame_idx, result in enumerate(results):
        frame = result.plot()
        if frame is None:
            continue

        t = frame_idx / fps
        fh, fw = frame.shape[:2]

        x1 = int(roi_x1 * fw)
        y1 = int(roi_y1 * fh)
        x2 = int(roi_x2 * fw)
        y2 = int(roi_y2 * fh)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(
            frame,
            "No-parking / Occupied Zone",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )
        cv2.putText(
            frame,
            f"t={t:.1f}s",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        seen_in_roi = set()
        alert_now = False

        boxes = result.boxes
        if boxes is not None and boxes.xyxy is not None and len(boxes.xyxy) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            conf_arr = boxes.conf.cpu().numpy()

            if boxes.id is not None:
                ids = boxes.id.cpu().numpy().astype(int)
            else:
                ids = list(range(len(xyxy)))

            for idx, box in enumerate(xyxy):
                cls_id = int(cls_arr[idx])
                if cls_id not in VEHICLE_CLASSES:
                    continue

                track_id = int(ids[idx])
                label = CLS_NAMES.get(cls_id, str(cls_id))
                score = float(conf_arr[idx])

                left, top, right, bottom = box[:4]
                cx = (left + right) / 2
                cy = (top + bottom) / 2

                in_roi = x1 <= cx <= x2 and y1 <= cy <= y2

                if track_id not in states:
                    states[track_id] = {
                        "class": label,
                        "first_in": None,
                        "alerted": False,
                    }

                st = states[track_id]
                st["class"] = label

                if in_roi:
                    seen_in_roi.add(track_id)

                    if st["first_in"] is None:
                        st["first_in"] = t

                    if (not st["alerted"]) and (t - st["first_in"] >= dwell_sec):
                        st["alerted"] = True
                        alert_now = True
                        events.append(
                            {
                                "time": t,
                                "track_id": track_id,
                                "class": label,
                                "confidence": score,
                                "event": "消防通道占用告警",
                            }
                        )

        # 目标离开ROI后，重新计时
        for track_id, st in states.items():
            if track_id not in seen_in_roi:
                st["first_in"] = None
                st["alerted"] = False

        if alert_now:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
            cv2.putText(
                frame,
                "ALERT: Occupied too long",
                (x1, max(55, y1 + 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h))

        writer.write(frame)
        frame_count += 1

    writer.release()

    if frame_count == 0:
        raise gr.Error("视频中没有可处理的帧。")

    # 写出CSV告警记录
    with open(out_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        f.write("time_s,track_id,class,confidence,event\n")
        for e in events:
            f.write(
                f"{e['time']:.2f},{e['track_id']},{e['class']},"
                f"{e['confidence']:.3f},{e['event']}\n"
            )

    if events:
        report = "检测到以下占用事件：\n"
        for e in events:
            report += (
                f"{e['time']:.1f}s | ID {e['track_id']} | {e['class']} | "
                f"置信度 {e['confidence']:.2f} | {e['event']}\n"
            )
    else:
        report = "未检测到持续占用事件。可尝试降低置信度阈值、缩短停留时间或调整ROI范围。"

    return out_video_path, report, out_csv_path


with gr.Blocks(title="校园宿舍楼道消防通道占用巡检") as demo:
    gr.Markdown(
        """
        # 校园宿舍楼道消防通道占用巡检

        上传一段楼道或通道视频，系统会使用 YOLO11 检测车辆目标，
        使用 ByteTrack 保持跟踪 ID，并在车辆进入蓝色区域且持续停留超过阈值时触发告警。
        """
    )

    with gr.Row():
        with gr.Column():
            input_video = gr.Video(label="上传巡检视频")
            conf_slider = gr.Slider(
                minimum=0.05,
                maximum=0.90,
                value=0.25,
                step=0.05,
                label="置信度阈值",
            )
            dwell_slider = gr.Slider(
                minimum=0.5,
                maximum=10.0,
                value=2.0,
                step=0.5,
                label="持续停留告警阈值（秒）",
            )

        with gr.Column():
            roi_x1 = gr.Slider(0.0, 1.0, 0.15, step=0.01, label="ROI 左边界比例")
            roi_y1 = gr.Slider(0.0, 1.0, 0.10, step=0.01, label="ROI 上边界比例")
            roi_x2 = gr.Slider(0.0, 1.0, 0.85, step=0.01, label="ROI 右边界比例")
            roi_y2 = gr.Slider(0.0, 1.0, 0.90, step=0.01, label="ROI 下边界比例")
            run_btn = gr.Button("开始分析", variant="primary")

    with gr.Row():
        output_video = gr.Video(label="标注结果视频")
        alert_text = gr.Textbox(label="告警记录", lines=12)

    csv_file = gr.File(label="下载告警CSV")

    run_btn.click(
        fn=analyze_video,
        inputs=[
            input_video,
            conf_slider,
            dwell_slider,
            roi_x1,
            roi_y1,
            roi_x2,
            roi_y2,
        ],
        outputs=[output_video, alert_text, csv_file],
    )


if __name__ == "__main__":
    demo.launch()
