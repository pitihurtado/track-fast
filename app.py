import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch


APP_TITLE = "TRACK FAST · Basketball Video Tracker"
INFERENCE_FPS = 15.0
INFERENCE_WIDTH = 640

MODEL = None


def _load_model():
    global MODEL
    if not torch.cuda.is_available():
        raise gr.Error("Activa GPU en Colab: Entorno de ejecución > Cambiar tipo > T4 GPU")
    if MODEL is None:
        MODEL = torch.hub.load(
            "facebookresearch/co-tracker",
            "cotracker3_offline",
            trust_repo=True,
        ).to("cuda").eval()
    return MODEL


def _read_video_for_tracking(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise gr.Error("No se ha podido abrir el vídeo.")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    source_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = source_count / source_fps
    if duration > 25:
        cap.release()
        raise gr.Error("Esta primera versión admite clips de hasta 25 segundos.")

    stride = max(1, round(source_fps / INFERENCE_FPS))
    scale = min(1.0, INFERENCE_WIDTH / source_w)
    track_w = max(2, int(round(source_w * scale / 2) * 2))
    track_h = max(2, int(round(source_h * scale / 2) * 2))

    frames = []
    frame_i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if frame_i % stride == 0:
            small = cv2.resize(bgr, (track_w, track_h), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        frame_i += 1
    cap.release()
    if not frames:
        raise gr.Error("El vídeo no contiene fotogramas utilizables.")

    return {
        "video_path": video_path,
        "frames": np.stack(frames),
        "source_fps": float(source_fps),
        "source_w": source_w,
        "source_h": source_h,
        "stride": stride,
        "track_fps": float(source_fps / stride),
        "track_w": track_w,
        "track_h": track_h,
    }


def prepare_video(video_path):
    if not video_path:
        raise gr.Error("Sube primero un clip.")
    state = _read_video_for_tracking(video_path)
    maximum = len(state["frames"]) - 1
    return (
        state["frames"][0],
        state,
        gr.update(minimum=0, maximum=maximum, value=0, step=1),
        "Haz clic sobre el pecho del jugador que quieres seguir.",
        None,
    )


def show_frame(frame_index, state):
    if not state:
        return None, None, "Sube primero un clip."
    idx = int(np.clip(frame_index, 0, len(state["frames"]) - 1))
    return state["frames"][idx], None, "Ahora haz clic sobre el pecho del jugador."


def select_player(frame_index, state, evt: gr.SelectData):
    if not state:
        raise gr.Error("Sube primero un clip.")
    x, y = map(int, evt.index)
    idx = int(frame_index)
    preview = state["frames"][idx].copy()
    cv2.circle(preview, (x, y), 12, (255, 40, 40), 3, cv2.LINE_AA)
    cv2.drawMarker(preview, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
    point = {"frame": idx, "x": x, "y": y}
    return preview, point, f"Jugador marcado en el fotograma {idx}. Ya puedes crear el vídeo."


def _query_cloud(point, w, h, device):
    # Cinco puntos próximos al pecho hacen el seguimiento más resistente a cruces.
    radius = max(6, round(min(w, h) * 0.018))
    offsets = [(0, 0), (-radius, 0), (radius, 0), (0, -radius), (0, radius)]
    queries = []
    for dx, dy in offsets:
        x = float(np.clip(point["x"] + dx, 0, w - 1))
        y = float(np.clip(point["y"] + dy, 0, h - 1))
        queries.append([float(point["frame"]), x, y])
    return torch.tensor([queries], dtype=torch.float32, device=device)


def _track(state, point):
    model = _load_model()
    frames = state["frames"]
    video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().to("cuda")
    queries = _query_cloud(point, state["track_w"], state["track_h"], "cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        tracks, visible = model(video, queries=queries, backward_tracking=True)
    tracks = tracks[0].float().cpu().numpy()  # T, 5, 2
    visible = visible[0].cpu().numpy()        # T, 5
    del video, queries
    torch.cuda.empty_cache()

    centers = np.empty((len(tracks), 2), dtype=np.float32)
    confidence = np.zeros(len(tracks), dtype=bool)
    last = np.array([point["x"], point["y"]], dtype=np.float32)
    for i in range(len(tracks)):
        valid = tracks[i][visible[i]]
        if len(valid):
            last = np.median(valid, axis=0)
            confidence[i] = True
        centers[i] = last
    return centers, confidence


def _center_at_source_frame(frame_no, state, centers):
    track_pos = frame_no / state["stride"]
    lo = int(np.floor(track_pos))
    hi = min(lo + 1, len(centers) - 1)
    lo = min(lo, len(centers) - 1)
    alpha = track_pos - lo
    p = centers[lo] * (1.0 - alpha) + centers[hi] * alpha
    return (
        int(round(p[0] * state["source_w"] / state["track_w"])),
        int(round(p[1] * state["source_h"] / state["track_h"])),
    )


def _overlay_png(frame, overlay_path, center, width):
    if not overlay_path:
        return frame
    png = cv2.imread(overlay_path, cv2.IMREAD_UNCHANGED)
    if png is None:
        return frame
    if png.shape[2] == 3:
        alpha = np.full(png.shape[:2] + (1,), 255, dtype=np.uint8)
        png = np.concatenate([png, alpha], axis=2)
    ratio = width / png.shape[1]
    png = cv2.resize(png, (width, max(1, int(png.shape[0] * ratio))))
    h, w = png.shape[:2]
    x1 = center[0] - w // 2
    y1 = center[1] - h - 55
    x2, y2 = x1 + w, y1 + h
    fx1, fy1, fx2, fy2 = max(0, x1), max(0, y1), min(frame.shape[1], x2), min(frame.shape[0], y2)
    if fx1 >= fx2 or fy1 >= fy2:
        return frame
    crop = png[fy1-y1:fy2-y1, fx1-x1:fx2-x1]
    alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
    frame[fy1:fy2, fx1:fx2] = (
        alpha * crop[:, :, :3] + (1.0 - alpha) * frame[fy1:fy2, fx1:fx2]
    ).astype(np.uint8)
    return frame


def _draw_effect(frame, center, label, effect, color_bgr, overlay_path):
    x, y = center
    if effect == "Diana":
        cv2.circle(frame, (x, y), 42, color_bgr, 5, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 8, (255, 255, 255), -1, cv2.LINE_AA)
    elif effect == "Foco":
        shade = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.circle(shade, (x, y), 105, 255, -1, cv2.LINE_AA)
        dark = (frame.astype(np.float32) * 0.34).astype(np.uint8)
        frame[:] = np.where(shade[:, :, None] > 0, frame, dark)
        cv2.circle(frame, (x, y), 105, color_bgr, 4, cv2.LINE_AA)
    elif effect == "Glow":
        glow = frame.copy()
        cv2.circle(glow, (x, y), 65, color_bgr, 14, cv2.LINE_AA)
        glow = cv2.GaussianBlur(glow, (0, 0), 10)
        frame[:] = cv2.addWeighted(frame, 0.76, glow, 0.34, 0)
        cv2.circle(frame, (x, y), 50, color_bgr, 4, cv2.LINE_AA)

    if label:
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = 1.05
        thickness = 2
        (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
        tx = int(np.clip(x - tw // 2, 12, max(12, frame.shape[1] - tw - 12)))
        ty = max(th + 14, y - 75)
        cv2.rectangle(frame, (tx - 10, ty - th - 10), (tx + tw + 10, ty + 8), (12, 12, 12), -1)
        cv2.putText(frame, label, (tx, ty), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return _overlay_png(frame, overlay_path, center, width=105)


def create_video(state, point, label, overlay_path, effect, color):
    if not state or not point:
        raise gr.Error("Sube el vídeo y marca primero al jugador.")
    centers, confidence = _track(state, point)

    color_rgb = tuple(int(color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
    color_bgr = color_rgb[::-1]
    workdir = Path(tempfile.mkdtemp(prefix="track_fast_"))
    silent_path = workdir / "tracked_silent.mp4"
    output_path = workdir / "TRACK_FAST_RESULTADO.mp4"

    cap = cv2.VideoCapture(state["video_path"])
    writer = cv2.VideoWriter(
        str(silent_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        state["source_fps"],
        (state["source_w"], state["source_h"]),
    )
    frame_no = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        center = _center_at_source_frame(frame_no, state, centers)
        _draw_effect(frame, center, label.strip(), effect, color_bgr, overlay_path)
        writer.write(frame)
        frame_no += 1
    cap.release()
    writer.release()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg, "-y", "-i", str(silent_path), "-i", state["video_path"],
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "19", "-c:a", "aac", "-shortest", str(output_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        shutil.copyfile(silent_path, output_path)
    return str(output_path), f"Terminado: {frame_no} fotogramas procesados."


with gr.Blocks(title=APP_TITLE, theme=gr.themes.Soft(primary_hue="red")) as demo:
    gr.Markdown(
        "# TRACK FAST\n"
        "Sube el clip, elige un fotograma, marca el pecho del jugador y pulsa **CREAR VÍDEO**."
    )
    state = gr.State()
    selected_point = gr.State()
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="1 · SUBE EL CLIP", sources=["upload"], type="filepath")
            prepare = gr.Button("PREPARAR CLIP", variant="primary")
            frame_slider = gr.Slider(0, 1, value=0, step=1, label="2 · ELIGE EL FOTOGRAMA")
            frame_image = gr.Image(label="3 · HAZ CLIC SOBRE EL PECHO", interactive=True)
        with gr.Column():
            label = gr.Textbox(label="Texto encima del jugador", value="")
            overlay = gr.Image(label="Imagen PNG opcional", type="filepath", image_mode="RGBA")
            effect = gr.Radio(["Diana", "Foco", "Glow", "Solo texto/PNG"], value="Diana", label="Efecto")
            color = gr.ColorPicker(value="#FF2020", label="Color")
            run = gr.Button("CREAR VÍDEO", variant="primary", size="lg")
            status = gr.Textbox(label="Estado", interactive=False)
            video_output = gr.Video(label="RESULTADO")

    prepare.click(
        prepare_video,
        inputs=[video_input],
        outputs=[frame_image, state, frame_slider, status, selected_point],
    )
    frame_slider.change(
        show_frame,
        inputs=[frame_slider, state],
        outputs=[frame_image, selected_point, status],
    )
    frame_image.select(
        select_player,
        inputs=[frame_slider, state],
        outputs=[frame_image, selected_point, status],
    )
    run.click(
        create_video,
        inputs=[state, selected_point, label, overlay, effect, color],
        outputs=[video_output, status],
    )


if __name__ == "__main__":
    demo.queue().launch(share=True, debug=True)
