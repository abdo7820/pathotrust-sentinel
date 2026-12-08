"""Image -> Phikon-v2 embedding service (optional, deployed separately).

Same preprocessing as medtrust.serving.HFBackbone: the model's own
AutoImageProcessor, then the CLS token. Phikon-v2 is released under Owkin's
non-commercial licence.
"""
import hmac
import io
import os

from fastapi import FastAPI, Header, HTTPException, Request
from PIL import Image

MODEL_ID = "owkin/phikon-v2"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 4096 * 4096


def load_phikon():
    import torch
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).eval()

    def embed(image):
        with torch.inference_mode():
            x = proc(image, return_tensors="pt")
            return model(**x).last_hidden_state[0, 0].float().tolist()
    return embed


def create_app(embed=None):
    embed = embed or load_phikon()
    app = FastAPI(title="PathoTrust embedder")

    @app.get("/health")
    def health():
        return dict(status="ok", model=MODEL_ID)

    @app.post("/embed")
    async def embed_image(request: Request,
                          x_embedder_token: str | None = Header(None)):
        token = os.environ.get("EMBEDDER_TOKEN")
        if not token:
            raise HTTPException(503, "set EMBEDDER_TOKEN on the embedder")
        if not hmac.compare_digest((x_embedder_token or "").encode(),
                                   token.encode()):
            raise HTTPException(401, "wrong embedder token")
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_BYTES:
                raise HTTPException(413, "image larger than 10 MB")
        try:
            image = Image.open(io.BytesIO(bytes(data)))
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("image has too many pixels")
            image = image.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(422, f"not a usable image: {exc}") from exc
        return dict(embedding=embed(image))

    return app
