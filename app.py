
import os
import cv2
import tempfile
import subprocess
import numpy as np
import streamlit as st
import imageio_ffmpeg
import pandas as pd
from datetime import datetime
from collections import defaultdict
from ultralytics import YOLO


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SURAKSHA | Road Safety",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
.stApp { background:#101820; }
h1,h2,h3 { color:#F2F5F7 !important; }
p,label { color:#DCE4EA; }
section[data-testid="stSidebar"] { background:#172631; }
div[data-testid="stMetric"] {
    background:#203541;
    border:1px solid #38515E;
    padding:12px;
    border-radius:12px;
}
div.stButton > button {
    background:#008F83;
    color:white;
    border-radius:8px;
    font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background:linear-gradient(110deg,#173447,#087F78);
padding:24px;border-radius:15px;">
<h1 style="color:white;margin:0;">🛡️ SURAKSHA</h1>
<p style="color:#E8FFFF;margin:5px 0;">
AI-Powered Road Safety Monitoring System
</p>
<p style="color:#D3F4EF;margin:0;">
Protecting two-wheelers and pedestrians through intelligent monitoring
</p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 2. SESSION STATE AND ALERT SYSTEM
# =====================================================

if "alerts" not in st.session_state:
    st.session_state.alerts = []

if "alert_counter" not in st.session_state:
    st.session_state.alert_counter = 0

if "processed_video" not in st.session_state:
    st.session_state.processed_video = None


def create_alert(module, severity, message, source):
    """Create a controller alert."""

    st.session_state.alert_counter += 1

    alert = {
        "ID": st.session_state.alert_counter,
        "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "Module": module,
        "Severity": severity,
        "Message": message,
        "Source": source,
        "Status": "Pending"
    }

    st.session_state.alerts.insert(0, alert)


def create_alert_from_report(module, report, source):
    """Convert an analysis report into controller alerts."""

    warnings = report.get("warnings", [])

    if not warnings:
        return

    severity = (
        "HIGH"
        if any(
            word in report.get("status", "").upper()
            for word in ["VIOLATION", "LOW LIGHT", "APPROACHING"]
        )
        else "REVIEW"
    )

    for warning in warnings:
        create_alert(
            module,
            severity,
            warning,
            source
        )


# =====================================================
# 3. MODELS
# =====================================================

MODULES = [
    "Road Rule Violations",
    "Traffic & Vehicle Monitoring",
    "Pedestrian Safety",
    "Road & Environmental Conditions"
]

DESCRIPTIONS = {
    MODULES[0]: "Helmet detection and road-rule monitoring.",
    MODULES[1]: "Vehicle classification and traffic monitoring.",
    MODULES[2]: "Pedestrian tracking and proximity warnings.",
    MODULES[3]: "Brightness, contrast and visibility monitoring."
}

INFERENCE_SIZE = 416

COLORS = {
    "helmet": (0, 220, 0),
    "vehicle": (255, 220, 0),
    "pedestrian": (0, 255, 255),
    "rider": (0, 140, 255),
    "danger": (0, 0, 255),
    "warning": (0, 165, 255),
    "good": (0, 220, 0)
}


@st.cache_resource
def load_models():
    vehicle = YOLO("yolov8n.pt")

    if not os.path.exists("best.pt"):
        raise FileNotFoundError("best.pt is missing.")

    helmet = YOLO("best.pt")

    return vehicle, helmet


try:
    vehicle_model, helmet_model = load_models()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# =====================================================
# 4. DRAWING UTILITIES
# =====================================================

def draw_box(frame, box, label, color):

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.62
    thickness = 2

    (tw, th), _ = cv2.getTextSize(
        label, font, scale, thickness
    )

    top = max(0, y1 - th - 14)

    cv2.rectangle(
        frame,
        (x1, top),
        (min(w - 1, x1 + tw + 12), top + th + 12),
        (15, 25, 30),
        -1
    )

    cv2.putText(
        frame,
        label,
        (x1 + 5, top + th + 5),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


def add_banner(frame, message, color):

    h, w = frame.shape[:2]

    cv2.rectangle(
        frame, (0, 0), (w, 45),
        (15, 25, 30), -1
    )

    cv2.putText(
        frame,
        message[:75],
        (12, 30),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA
    )


# =====================================================
# 5. RIDER CLASSIFICATION
# =====================================================

def is_rider(person, motorcycles):

    px1, py1, px2, py2 = person

    area = max(
        1,
        (px2 - px1) * (py2 - py1)
    )

    for motorcycle in motorcycles:

        mx1, my1, mx2, my2 = motorcycle

        expanded_y1 = my1 - 0.35 * (my2 - my1)

        ix1 = max(px1, mx1)
        iy1 = max(py1, expanded_y1)
        ix2 = min(px2, mx2)
        iy2 = min(py2, my2)

        intersection = (
            max(0, ix2 - ix1) *
            max(0, iy2 - iy1)
        )

        if intersection / area > 0.08:
            return True

    return False


# =====================================================
# 6. VISIBILITY ANALYSIS
# =====================================================

def analyse_visibility(frame):

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    if brightness < 65:
        return brightness, contrast, "LOW LIGHT", COLORS["danger"]

    if brightness < 95 or contrast < 30:
        return brightness, contrast, "POOR VISIBILITY", COLORS["warning"]

    return brightness, contrast, "GOOD VISIBILITY", COLORS["good"]


# =====================================================
# 7. PROXIMITY ESTIMATE
# =====================================================

def proximity_ratio(person, vehicle):

    px = (person[0] + person[2]) / 2
    py = (person[1] + person[3]) / 2

    vx = (vehicle[0] + vehicle[2]) / 2
    vy = (vehicle[1] + vehicle[3]) / 2

    person_height = max(
        1,
        person[3] - person[1]
    )

    distance = np.sqrt(
        (px - vx) ** 2 + (py - vy) ** 2
    )

    return distance / person_height


# =====================================================
# 8. PHOTO DETECTION
# =====================================================

def detect_objects(frame, module):

    output = frame.copy()

    report = {
        "status": "Monitoring complete",
        "warnings": [],
        "metrics": {}
    }

    # MODULE 1: HELMET DETECTION

    if module == MODULES[0]:

        results = helmet_model.predict(
            frame,
            imgsz=INFERENCE_SIZE,
            conf=0.25,
            verbose=False
        )

        helmet_count = 0
        no_helmet_count = 0

        for result in results:
            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                name = str(
                    helmet_model.names[class_id]
                ).lower().replace("_", " ")

                if "without" in name or "no helmet" in name:

                    no_helmet_count += 1
                    label = f"NO HELMET {confidence:.0%}"
                    color = COLORS["danger"]

                else:

                    helmet_count += 1
                    label = f"{name.upper()} {confidence:.0%}"
                    color = COLORS["helmet"]

                draw_box(
                    output,
                    box.xyxy[0].tolist(),
                    label,
                    color
                )

        report["metrics"] = {
            "With helmet": helmet_count,
            "Without helmet": no_helmet_count
        }

        if no_helmet_count:

            report["status"] = "POSSIBLE HELMET VIOLATION"

            report["warnings"].append(
                f"{no_helmet_count} possible no-helmet detection(s)."
            )

        else:
            report["status"] = "HELMET CHECK COMPLETE"

    # MODULE 2: VEHICLE MONITORING

    elif module == MODULES[1]:

        results = vehicle_model.predict(
            frame,
            imgsz=INFERENCE_SIZE,
            conf=0.30,
            verbose=False
        )

        allowed = {
            "car", "motorcycle", "bus",
            "truck", "bicycle",
            "traffic light", "stop sign"
        }

        counts = defaultdict(int)

        for result in results:
            for box in result.boxes:

                name = vehicle_model.names[
                    int(box.cls[0])
                ]

                if name not in allowed:
                    continue

                counts[name] += 1

                confidence = float(box.conf[0])

                draw_box(
                    output,
                    box.xyxy[0].tolist(),
                    f"{name.upper()} {confidence:.0%}",
                    COLORS["vehicle"]
                )

        total = sum(
            counts[name]
            for name in [
                "car", "motorcycle",
                "bus", "truck", "bicycle"
            ]
        )

        report["metrics"] = {
            "Total vehicles": total,
            "Motorcycles": counts["motorcycle"],
            "Cars": counts["car"],
            "Buses": counts["bus"],
            "Trucks": counts["truck"]
        }

        if total >= 6:

            report["status"] = "HIGH VEHICLE PRESENCE - REVIEW"

            report["warnings"].append(
                "High vehicle presence detected. Review traffic conditions."
            )

        else:
            report["status"] = "VEHICLE MONITORING COMPLETE"

    # MODULE 3: PEDESTRIAN SAFETY

    elif module == MODULES[2]:

        results = vehicle_model.predict(
            frame,
            imgsz=INFERENCE_SIZE,
            conf=0.30,
            verbose=False
        )

        persons = []
        motorcycles = []
        vehicles = []

        for result in results:
            for box in result.boxes:

                name = vehicle_model.names[
                    int(box.cls[0])
                ]

                coords = box.xyxy[0].tolist()

                if name == "person":
                    persons.append(coords)

                elif name == "motorcycle":
                    motorcycles.append(coords)
                    vehicles.append(coords)

                elif name in {"car", "bus", "truck"}:
                    vehicles.append(coords)

        pedestrians = []

        for person in persons:

            if is_rider(person, motorcycles):

                draw_box(
                    output,
                    person,
                    "RIDER",
                    COLORS["rider"]
                )

            else:

                pedestrians.append(person)

                draw_box(
                    output,
                    person,
                    "PEDESTRIAN",
                    COLORS["pedestrian"]
                )

        for motorcycle in motorcycles:

            draw_box(
                output,
                motorcycle,
                "MOTORCYCLE",
                COLORS["vehicle"]
            )

        close_count = 0

        for person in pedestrians:

            nearest = min(
                [
                    proximity_ratio(person, vehicle)
                    for vehicle in vehicles
                ],
                default=float("inf")
            )

            if nearest < 2.2:

                close_count += 1

                draw_box(
                    output,
                    person,
                    "PROXIMITY - REVIEW",
                    COLORS["warning"]
                )

        report["metrics"] = {
            "Pedestrians": len(pedestrians),
            "Riders": len(persons) - len(pedestrians),
            "Motorcycles": len(motorcycles),
            "Proximity cases": close_count
        }

        if close_count:

            report["status"] = "PEDESTRIAN PROXIMITY WARNING"

            report["warnings"].append(
                f"{close_count} pedestrian(s) appear close to vehicles."
            )

        else:
            report["status"] = "PEDESTRIAN MONITORING COMPLETE"

    # MODULE 4: ENVIRONMENT

    elif module == MODULES[3]:

        brightness, contrast, status, color = (
            analyse_visibility(frame)
        )

        report["metrics"] = {
            "Brightness": round(brightness, 1),
            "Contrast": round(contrast, 1)
        }

        report["status"] = status

        if status != "GOOD VISIBILITY":

            report["warnings"].append(
                f"{status}: visibility needs review."
            )

        overlay = output.copy()

        cv2.rectangle(
            overlay,
            (10, 60),
            (440, 175),
            (15, 25, 30),
            -1
        )

        cv2.addWeighted(
            overlay, 0.8, output, 0.2, 0, output
        )

        cv2.putText(
            output,
            f"VISIBILITY: {status}",
            (25, 100),
            cv2.FONT_HERSHEY_DUPLEX,
            0.7,
            color,
            2
        )

        cv2.putText(
            output,
            f"Brightness: {brightness:.1f}",
            (25, 135),
            cv2.FONT_HERSHEY_DUPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output,
            f"Contrast: {contrast:.1f}",
            (25, 165),
            cv2.FONT_HERSHEY_DUPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    color = (
        COLORS["warning"]
        if report["warnings"]
        else COLORS["good"]
    )

    add_banner(output, report["status"], color)

    return output, report


# =====================================================
# 9. PEDESTRIAN TRACKING
# =====================================================

def track_pedestrian_video(
    frame,
    pair_history,
    pair_streaks,
    seen_pairs
):

    output = frame.copy()

    results = vehicle_model.track(
        frame,
        imgsz=INFERENCE_SIZE,
        conf=0.30,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    persons = []
    motorcycles = []
    vehicles = []

    for result in results:

        if result.boxes is None or result.boxes.id is None:
            continue

        ids = result.boxes.id.int().cpu().tolist()
        boxes = result.boxes.xyxy.cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()

        for track_id, coords, class_id in zip(
            ids, boxes, classes
        ):

            name = vehicle_model.names[class_id]

            if name == "person":
                persons.append((track_id, coords))

            elif name == "motorcycle":
                motorcycles.append((track_id, coords))
                vehicles.append((track_id, coords))

            elif name in {"car", "bus", "truck"}:
                vehicles.append((track_id, coords))

    pedestrians = []

    for track_id, person in persons:

        if is_rider(
            person,
            [m[1] for m in motorcycles]
        ):

            draw_box(
                output,
                person,
                f"RIDER ID:{track_id}",
                COLORS["rider"]
            )

        else:

            pedestrians.append((track_id, person))

            draw_box(
                output,
                person,
                f"PEDESTRIAN ID:{track_id}",
                COLORS["pedestrian"]
            )

    for track_id, vehicle in vehicles:

        draw_box(
            output,
            vehicle,
            f"VEHICLE ID:{track_id}",
            COLORS["vehicle"]
        )

    frame_pairs = set()
    approaching_pairs = set()

    for person_id, person in pedestrians:

        nearest = float("inf")
        nearest_id = None

        for vehicle_id, vehicle in vehicles:

            distance = proximity_ratio(
                person, vehicle
            )

            if distance < nearest:
                nearest = distance
                nearest_id = vehicle_id

        if nearest_id is None:
            continue

        pair = (person_id, nearest_id)

        pair_history[pair].append(nearest)

        if len(pair_history[pair]) > 5:
            pair_history[pair].pop(0)

        if nearest < 2.2:
            pair_streaks[pair] += 1
        else:
            pair_streaks[pair] = 0

        persistent = pair_streaks[pair] >= 3

        history = pair_history[pair]

        getting_closer = (
            len(history) >= 4
            and history[-1] < history[0] * 0.85
        )

        if persistent:

            frame_pairs.add(pair)
            seen_pairs.add(pair)

            label = (
                "APPROACHING - REVIEW"
                if getting_closer
                else "PROXIMITY - REVIEW"
            )

            draw_box(
                output,
                person,
                label,
                COLORS["warning"]
            )

            if getting_closer:
                approaching_pairs.add(pair)

    if approaching_pairs:

        add_banner(
            output,
            "APPROACHING PROXIMITY - HUMAN REVIEW",
            COLORS["danger"]
        )

    elif frame_pairs:

        add_banner(
            output,
            "PERSISTENT PROXIMITY - REVIEW",
            COLORS["warning"]
        )

    else:

        add_banner(
            output,
            "PEDESTRIAN TRACKING ACTIVE",
            COLORS["good"]
        )

    return output, {
        "pedestrians": len(pedestrians),
        "vehicles": len(vehicles),
        "warning_pairs": frame_pairs,
        "approaching_pairs": approaching_pairs
    }


# =====================================================
# 10. REPORT DISPLAY
# =====================================================

def show_report(report):

    st.subheader("🛡️ SURAKSHA Safety Report")

    if report["warnings"]:

        st.error("⚠️ " + report["status"])

        for warning in report["warnings"]:
            st.warning(warning)

    else:
        st.success("✅ " + report["status"])

    metrics = report["metrics"]

    if metrics:

        columns = st.columns(len(metrics))

        for column, (name, value) in zip(
            columns, metrics.items()
        ):
            column.metric(name, value)


# =====================================================
# 11. VIDEO PROCESSING
# =====================================================

def process_video(video_file, module):

    with tempfile.TemporaryDirectory() as folder:

        extension = (
            os.path.splitext(video_file.name)[1]
            or ".mp4"
        )

        input_path = os.path.join(
            folder, "input" + extension
        )

        raw_path = os.path.join(folder, "raw.mp4")
        final_path = os.path.join(folder, "final.mp4")

        with open(input_path, "wb") as f:
            f.write(video_file.getbuffer())

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            raise ValueError("Could not open uploaded video.")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 25

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = cv2.VideoWriter(
            raw_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise ValueError("Could not create output video.")

        progress = st.progress(0)
        status = st.empty()

        frame_count = 0
        warning_frames = 0

        pair_history = defaultdict(list)
        pair_streaks = defaultdict(int)
        seen_pairs = set()
        approaching_pairs = set()

        max_pedestrians = 0
        max_vehicles = 0

        interval = max(
            1,
            total // 100
        ) if total > 0 else 5

        try:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                if module == MODULES[2]:

                    processed, data = track_pedestrian_video(
                        frame,
                        pair_history,
                        pair_streaks,
                        seen_pairs
                    )

                    if data["warning_pairs"]:
                        warning_frames += 1

                    approaching_pairs.update(
                        data["approaching_pairs"]
                    )

                    max_pedestrians = max(
                        max_pedestrians,
                        data["pedestrians"]
                    )

                    max_vehicles = max(
                        max_vehicles,
                        data["vehicles"]
                    )

                else:

                    processed, report = detect_objects(
                        frame, module
                    )

                    if report["warnings"]:
                        warning_frames += 1

                writer.write(processed)
                frame_count += 1

                if (
                    frame_count % interval == 0
                    or frame_count == total
                ):

                    if total > 0:
                        progress.progress(
                            min(frame_count / total, 1.0)
                        )

                    status.text(
                        f"Processed {frame_count} / {total} frames"
                    )

        finally:

            cap.release()
            writer.release()

        if frame_count == 0:
            raise ValueError("No frames were processed.")

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        command = [
            ffmpeg,
            "-y",
            "-i", raw_path,
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            final_path
        ]

        conversion = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if conversion.returncode != 0:
            raise RuntimeError(
                conversion.stderr[-1200:]
            )

        with open(final_path, "rb") as f:
            video_bytes = f.read()

        progress.progress(1.0)

        status.success(
            f"Completed {frame_count} frames."
        )

        if module == MODULES[2]:

            report = {
                "status": "PEDESTRIAN TRACKING COMPLETE",
                "warnings": [],
                "metrics": {
                    "Frames processed": frame_count,
                    "Warning frames": warning_frames,
                    "Distinct flagged pairs": len(seen_pairs),
                    "Approaching image trends": len(approaching_pairs),
                    "Maximum pedestrians": max_pedestrians,
                    "Maximum vehicles": max_vehicles
                }
            }

            if seen_pairs:
                report["warnings"].append(
                    "Persistent pedestrian-vehicle image proximity detected. Human review required."
                )

            if approaching_pairs:
                report["warnings"].append(
                    "Some pairs showed decreasing relative image distance. This is not a confirmed collision prediction."
                )

        else:

            report = {
                "status": "VIDEO ANALYSIS COMPLETE",
                "warnings": (
                    ["Warnings appeared during video analysis."]
                    if warning_frames else []
                ),
                "metrics": {
                    "Frames processed": frame_count,
                    "Frames with warnings": warning_frames
                }
            }

        return video_bytes, report


# =====================================================
# 12. SIDEBAR
# =====================================================

st.sidebar.markdown("## 🛡️ SURAKSHA")

selected_module = st.sidebar.radio(
    "Select Safety Module",
    MODULES
)

st.sidebar.info(
    DESCRIPTIONS[selected_module]
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Protecting two-wheelers. Protecting pedestrians."
)


# =====================================================
# 13. MAIN TABS
# =====================================================

photo_tab, video_tab, control_tab = st.tabs([
    "📷 Photo Analysis",
    "🎥 Video Analysis",
    "🚨 Controller Dashboard"
])


# =====================================================
# 14. PHOTO ANALYSIS
# =====================================================

with photo_tab:

    st.header("Photo Safety Analysis")

    uploaded_image = st.file_uploader(
        "Upload a road image",
        type=["jpg", "jpeg", "png"],
        key="photo_upload"
    )

    if uploaded_image:

        array = np.frombuffer(
            uploaded_image.getvalue(),
            np.uint8
        )

        image = cv2.imdecode(
            array,
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("Could not read image.")

        else:

            st.image(
                cv2.cvtColor(
                    image, cv2.COLOR_BGR2RGB
                ),
                caption="Original Road Image",
                use_container_width=True
            )

            if st.button(
                "🔍 Analyse Photo",
                key="analyse_photo"
            ):

                with st.spinner("Analysing road image..."):

                    result, report = detect_objects(
                        image,
                        selected_module
                    )

                st.subheader("Detection Result")

                st.image(
                    cv2.cvtColor(
                        result, cv2.COLOR_BGR2RGB
                    ),
                    use_container_width=True
                )

                show_report(report)

                create_alert_from_report(
                    selected_module,
                    report,
                    "Photo Analysis"
                )


# =====================================================
# 15. VIDEO ANALYSIS
# =====================================================

with video_tab:

    st.header("Video Safety Analysis")

    uploaded_video = st.file_uploader(
        "Upload a road video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button(
            "🎥 Analyse Video",
            key="analyse_video"
        ):

            st.session_state.processed_video = None

            try:

                video_bytes, report = process_video(
                    uploaded_video,
                    selected_module
                )

                st.session_state.processed_video = video_bytes
                st.session_state.video_module = selected_module
                st.session_state.video_report = report

                create_alert_from_report(
                    selected_module,
                    report,
                    "Video Analysis"
                )

            except Exception as e:

                st.error(
                    f"Video processing error: {e}"
                )

    if (
        st.session_state.processed_video is not None
        and st.session_state.get("video_module")
        == selected_module
    ):

        st.markdown("---")
        st.subheader("Processed Safety Video")

        st.video(
            st.session_state.processed_video,
            format="video/mp4"
        )

        show_report(
            st.session_state.video_report
        )

        st.download_button(
            "⬇️ Download Processed Video",
            data=st.session_state.processed_video,
            file_name="SURAKSHA_processed.mp4",
            mime="video/mp4"
        )


# =====================================================
# 16. TRAFFIC CONTROLLER DASHBOARD
# =====================================================

with control_tab:

    st.header("🚨 Traffic Control Room")
    st.caption(
        "Central dashboard for reviewing road-safety alerts generated by SURAKSHA."
    )

    alerts = st.session_state.alerts

    pending = sum(
        1 for a in alerts
        if a["Status"] == "Pending"
    )

    acknowledged = sum(
        1 for a in alerts
        if a["Status"] == "Acknowledged"
    )

    resolved = sum(
        1 for a in alerts
        if a["Status"] == "Resolved"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Alerts", len(alerts))
    col2.metric("Pending", pending)
    col3.metric("Acknowledged", acknowledged)
    col4.metric("Resolved", resolved)

    st.markdown("---")

    st.subheader("Alert Management")

    if not alerts:

        st.info(
            "No alerts yet. Run an analysis in Photo or Video Analysis to generate controller alerts."
        )

    else:

        filter_status = st.selectbox(
            "Filter alerts",
            ["All", "Pending", "Acknowledged", "Resolved"]
        )

        visible_alerts = [
            a for a in alerts
            if filter_status == "All"
            or a["Status"] == filter_status
        ]

        for alert in visible_alerts:

            severity = alert["Severity"]

            if severity == "HIGH":
                heading = f"🔴 HIGH PRIORITY — Alert #{alert['ID']}"
            else:
                heading = f"🟠 REVIEW REQUIRED — Alert #{alert['ID']}"

            with st.expander(
                heading + " | " + alert["Status"],
                expanded=(alert["Status"] == "Pending")
            ):

                st.write("**Time:**", alert["Time"])
                st.write("**Module:**", alert["Module"])
                st.write("**Message:**", alert["Message"])
                st.write("**Source:**", alert["Source"])
                st.write("**Current status:**", alert["Status"])

                c1, c2 = st.columns(2)

                if alert["Status"] == "Pending":

                    if c1.button(
                        "Acknowledge",
                        key=f"ack_{alert['ID']}"
                    ):
                        alert["Status"] = "Acknowledged"
                        st.rerun()

                if alert["Status"] != "Resolved":

                    if c2.button(
                        "Mark Resolved",
                        key=f"resolve_{alert['ID']}"
                    ):
                        alert["Status"] = "Resolved"
                        st.rerun()

    st.markdown("---")

    st.subheader("Controller Alert History")

    if alerts:

        history = pd.DataFrame(alerts)

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        csv = history.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Alert History (CSV)",
            data=csv,
            file_name="SURAKSHA_alert_history.csv",
            mime="text/csv"
        )

    else:
        st.caption("Alert history will appear here after analysis.")

    st.markdown("---")

    st.caption(
        "Controller dashboard prototype | Alerts require human verification."
    )


# =====================================================
# 17. FOOTER
# =====================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;color:#9FB3C0;padding:12px;">
<b>SURAKSHA</b> | AI-Powered Road Safety Monitoring<br>
<small>Experimental prototype. Alerts require human verification.</small>
</div>
""", unsafe_allow_html=True)
