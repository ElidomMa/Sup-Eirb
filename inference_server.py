"""Serveur local au tunnel SSH, inférence exclusivement CUDA."""

from contextlib import asynccontextmanager
import logging
import os
from threading import Lock

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request as HttpRequest
from pydantic import BaseModel

from pipeline import Frame, Request, process_pair
from remote_inference import decode_image, encode_image
from super_resolution import create_processor

SCALE = int(os.environ.get("SUP_EIRB_SCALE", "2"))
NAMES = ("U-Net", "SPAN")
lock = Lock()
processors = None
gpu_info = None


def verify_cuda():
    for processor in processors:
        if (processor.verify_device() != "cuda:0"
                or processor.last_input_device != "cuda:0"
                or processor.last_output_device != "cuda:0"):
            raise RuntimeError("Inférence hors du GPU CUDA sélectionné.")


@asynccontextmanager
async def lifespan(app):
    global processors, gpu_info
    if os.environ.get("SUP_EIRB_SERVER"):
        raise RuntimeError("SUP_EIRB_SERVER doit être absent sur le serveur.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Un seul GPU CUDA doit être visible. Utilisez start_server.sh.")
    gpu = torch.cuda.get_device_name(0)
    if "RTX 6000 Ada" not in gpu and not os.environ.get("SUP_EIRB_ALLOW_ANY_GPU"):
        raise RuntimeError(f"GPU inattendu : {gpu}")
    torch.cuda.set_device(0)
    loaded = []
    try:
        for name in NAMES:
            loaded.append(create_processor(name, SCALE, device="cuda:0", precision="fp32"))
        processors = tuple(loaded)
        # Une vraie inférence vérifie poids, entrées et sorties sur CUDA.
        sample = np.zeros((32, 32, 3), np.uint8)
        process_pair(processors, Request(Frame(sample, 0, 0), (32, 32), 0))
        verify_cuda()
        gpu_info = dict(gpu=gpu, device="cuda:0", physical_gpu=1,
                        visible_device=os.environ.get("CUDA_VISIBLE_DEVICES"),
                        torch=torch.__version__, cuda=torch.version.cuda,
                        scale=SCALE, models=NAMES, cuda_verified=True,
                        stream=dict(path="/ws", models=stream_catalog(),
                                    precision=STREAM_PRECISION))
        logging.getLogger("uvicorn.error").info("CUDA vérifié : %s", gpu_info)
        yield
    finally:
        for processor in loaded:
            processor.close()
        for processor in _stream_cache.values():
            processor.close()


app = FastAPI(lifespan=lifespan)


class InferenceInput(BaseModel):
    image: str
    scale: int
    # Facultatif : l'application desktop ne demande que le modèle affiché.
    models: list[str] | None = None


@app.get("/health")
def health():
    return gpu_info


@app.post("/infer")
async def infer(request: HttpRequest):
    # Refuser les requêtes trop grandes avant le décodage.
    body = await request.body()
    if len(body) > 4_000_000:
        raise HTTPException(413, "Capture trop volumineuse.")
    try:
        payload = InferenceInput.model_validate_json(body)
        image = decode_image(payload.image)
        if payload.scale != SCALE or image.shape[0] > 360 or image.shape[1] > 640:
            raise ValueError("Facteur ou dimensions incompatibles (maximum 640×360).")
        if payload.models is not None and (not payload.models
                                           or not set(payload.models) <= set(NAMES)):
            raise ValueError(f"Modèles disponibles : {', '.join(NAMES)}.")
    except Exception as exc:
        raise HTTPException(422, str(exc)) from exc
    if not lock.acquire(blocking=False):
        raise HTTPException(503, "GPU occupé, réessayez.")
    try:
        # Le travail CUDA et PNG reste hors de la boucle HTTP.
        from starlette.concurrency import run_in_threadpool
        if payload.models is None:
            return await run_in_threadpool(run_pair, image)
        return await run_in_threadpool(run_selected, image, payload.models)
    finally:
        lock.release()


def run_pair(image):
    result = process_pair(processors, Request(Frame(image, 0, 0),
                          (image.shape[1], image.shape[0]), 0))
    verify_cuda()
    return dict(images={name: encode_image(output) for name, output in zip(NAMES, result.images)},
                milliseconds=dict(zip(NAMES, result.milliseconds)),
                network_ms=dict(zip(NAMES, result.network_ms)))


def run_selected(image, names):
    """Inférence des seuls modèles demandés, avec une seule mise en tenseur."""
    selected = [processor for name, processor in zip(NAMES, processors) if name in names]
    tensor = selected[0].prepare_input(image)
    images, milliseconds, network = {}, {}, {}
    for processor in selected:
        output, elapsed = processor.infer_prepared(tensor, image.shape)
        images[processor.name] = encode_image(output)
        milliseconds[processor.name] = elapsed
        network[processor.name] = processor.last_timings.get("network_ms", elapsed)
    verify_cuda()
    return dict(images=images, milliseconds=milliseconds, network_ms=network)


# --------------------------------------------------------------------------
# Flux WebSocket persistant (application desktop) : une connexion, la dernière
# image seulement, modèles chargés une fois, FP16 validé contre FP32.
# --------------------------------------------------------------------------
import asyncio
from concurrent.futures import ThreadPoolExecutor
import time as _time

from fastapi import WebSocket, WebSocketDisconnect

import stream_protocol
from super_resolution import supported_scales

STREAM_PRECISION = os.environ.get("SUP_EIRB_PRECISION", "fp16")
STREAM_MODELS = ("U-Net", "SPAN", "EDSR")
MAX_STREAM_PIXELS = 1280 * 720
_gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cuda")  # un seul thread CUDA
_stream_cache = {}
_stream_precision = {}


def stream_catalog():
    return {name: list(supported_scales(name)) for name in STREAM_MODELS if supported_scales(name)}


def _timed(processor, image, runs=3):
    processor.upscale(image)
    torch.cuda.synchronize()
    started = _time.perf_counter()
    for _ in range(runs):
        output, _ = processor.upscale(image)
    torch.cuda.synchronize()
    return (_time.perf_counter() - started) * 1000 / runs, output


def _validated_processor(name, scale):
    """Charge une fois ; garde FP16 seulement si l'écart à FP32 reste négligeable."""
    key = (name, scale)
    if key in _stream_cache:
        return _stream_cache[key]
    reference = create_processor(name, scale, device="cuda:0", precision="fp32")
    chosen, precision = reference, "fp32"
    if STREAM_PRECISION == "fp16":
        candidate = create_processor(name, scale, device="cuda:0", precision="fp16")
        sample = stream_protocol.validation_image()
        ms32, a = _timed(reference, sample)
        ms16, b = _timed(candidate, sample)
        mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
        psnr = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
        # FP16 seulement s'il est fidèle ET réellement plus rapide sur ce GPU.
        if psnr >= 40 and ms16 < ms32 * 0.95:
            chosen, precision = candidate, "fp16"
            reference.close()
        else:
            candidate.close()
        logging.getLogger("uvicorn.error").info(
            "%s x%d : FP32 %.1f ms, FP16 %.1f ms, écart %.1f dB -> %s",
            name, scale, ms32, ms16, psnr, precision)
    _stream_cache[key] = chosen
    _stream_precision[key] = precision
    return chosen


def _stream_infer(header, payload, received_at):
    started = _time.perf_counter()
    image = stream_protocol.decode(payload, header.get("codec", "png"))
    decoded = _time.perf_counter()
    name, scale = header["model"], int(header["scale"])
    if name not in STREAM_MODELS or scale not in supported_scales(name):
        raise ValueError(f"{name} x{scale} indisponible sur le serveur.")
    if image.shape[0] * image.shape[1] > MAX_STREAM_PIXELS:
        raise ValueError("Image trop grande (maximum 1280×720).")
    processor = _validated_processor(name, scale)
    loaded = _time.perf_counter()
    output, _ = processor.infer_prepared(processor.prepare_input(image), image.shape)
    inferred = _time.perf_counter()
    data = stream_protocol.encode(output, header.get("out_codec", "jpeg"),
                                  int(header.get("quality", 90)))
    encoded = _time.perf_counter()
    return data, {"decode_ms": (decoded - started) * 1000, "load_ms": (loaded - decoded) * 1000,
                  "infer_ms": (inferred - loaded) * 1000,
                  "gpu_ms": processor.last_timings.get("network_ms", 0.0),
                  "encode_ms": (encoded - inferred) * 1000,
                  "server_ms": (encoded - started) * 1000,
                  "queue_ms": (started - received_at) * 1000,
                  "precision": _stream_precision[(name, scale)]}


@app.websocket("/ws")
async def stream(websocket: WebSocket):
    await websocket.accept()
    latest = {"message": None, "dropped": 0}
    ready = asyncio.Event()
    closed = asyncio.Event()

    async def receive():
        try:
            while True:
                message = await websocket.receive_bytes()
                if latest["message"] is not None:
                    latest["dropped"] += 1  # image plus récente arrivée : l'ancienne est ignorée
                latest["message"] = (message, _time.perf_counter())
                ready.set()
        except (WebSocketDisconnect, RuntimeError):
            closed.set()
            ready.set()

    receiver = asyncio.create_task(receive())
    loop = asyncio.get_running_loop()
    try:
        while not closed.is_set():
            await ready.wait()
            ready.clear()
            item, latest["message"] = latest["message"], None
            if item is None:
                continue
            message, received_at = item
            header, payload = stream_protocol.unpack(message)
            try:
                data, timings = await loop.run_in_executor(_gpu, _stream_infer, header,
                                                           bytes(payload), received_at)
                timings["dropped"] = latest["dropped"]
                reply = stream_protocol.pack({"id": header["id"], "model": header["model"],
                                              "scale": header["scale"],
                                              "codec": header.get("out_codec", "jpeg"),
                                              "timings": timings}, data)
            except Exception as exc:
                reply = stream_protocol.pack({"id": header.get("id"), "error": str(exc)})
            await websocket.send_bytes(reply)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        receiver.cancel()
