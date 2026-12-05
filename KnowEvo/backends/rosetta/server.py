import os
import sys
import asyncio
import logging
import re
import traceback
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StrictStr

sys.path.append(os.getcwd())

from KnowEvo.pl.esmfold_manager import ESMFoldManager
from KnowEvo.pl.config import Config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

SUPPORTED_RESIDUES = "ACDEFGHIKLMNPQRSTVWYX"
SUPPORTED_RESIDUE_SET = frozenset(SUPPORTED_RESIDUES)
ALLOWED_SEQ_RE = re.compile(rf"^[{SUPPORTED_RESIDUES}]+$")

class SequenceRequest(BaseModel):
    sequence: StrictStr

def _summarize_sequence(seq: str, head_len: int = 32, tail_len: int = 16) -> str:
    if not seq:
        return "<empty>"
    if len(seq) <= head_len + tail_len:
        return seq
    return f"{seq[:head_len]}...{seq[-tail_len:]}"

def _get_invalid_sequence_details(seq: str, max_items: int = 10) -> tuple[str, int]:
    details = []
    for idx, ch in enumerate(seq, start=1):
        if ch.upper() not in SUPPORTED_RESIDUE_SET:
            details.append(f"{idx}:{ch}")
            if len(details) >= max_items:
                break
    return ",".join(details), len(details)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global manager
    try:
        devices = Config['esmfold']['devices']
        logger.info(f"Initializing ESMFoldManager on devices: {devices}")
        manager = ESMFoldManager(device_ids=devices)
        manager._load_model() 
    except Exception as e:
        logger.error("Failed to initialize ESMFoldManager: %s", e)
        logger.error("Traceback:\n%s", traceback.format_exc())
        raise e
    
    yield
    
    logger.info("Shutting down ESMFoldManager...")
    if manager:
        manager.close(remove_pdb_cache=True)

app = FastAPI(lifespan=lifespan)
manager = None

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    body_bytes = await request.body()
    body_text = body_bytes.decode("utf-8", errors="replace") if body_bytes else ""
    logger.error("Request validation failed: %s", exc)
    if body_text:
        logger.error("Invalid request body (truncated): %s", body_text[:2000])
    return JSONResponse(status_code=422, content={"detail": exc.errors()})

def _normalize_request_sequence(request: SequenceRequest) -> str:
    seq = request.sequence.strip().upper()
    if not seq:
        logger.warning("Empty sequence received")
        raise HTTPException(status_code=400, detail="Empty sequence")
    if not ALLOWED_SEQ_RE.fullmatch(seq):
        invalid_info, invalid_count = _get_invalid_sequence_details(seq)
        logger.warning(
            "Invalid sequence chars, len=%d, head=%s, invalid_count=%d, invalid_positions=%s",
            len(seq),
            _summarize_sequence(seq),
            invalid_count,
            invalid_info or "<none>",
        )
        raise HTTPException(status_code=400, detail=f"Unsupported residue codes; allowed: {SUPPORTED_RESIDUES}")
    return seq


async def _await_manager_future(future):
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, future.result)
    if isinstance(result, Exception):
        logger.error("Error processing sequence: %s", result)
        raise HTTPException(status_code=500, detail=str(result))
    if not isinstance(result, dict):
        logger.error("Unexpected result type from manager: %s", type(result).__name__)
        raise HTTPException(status_code=500, detail="Invalid scorer response")
    return result


@app.post("/predict")
async def predict(request: SequenceRequest):
    if not manager:
        raise HTTPException(status_code=503, detail="Server not initialized")

    try:
        seq = _normalize_request_sequence(request)
        future = manager.submit_prompt(seq)
        result = await _await_manager_future(future)
        if "structure" not in result:
            result = {**result, "structure": None}
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Unexpected error: %s", e)
        logger.error("Traceback:\n%s", traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/structure")
async def structure(request: SequenceRequest):
    if not manager:
        raise HTTPException(status_code=503, detail="Server not initialized")

    try:
        seq = _normalize_request_sequence(request)
        submit_structure = getattr(manager, "submit_structure", None)
        if callable(submit_structure):
            future = submit_structure(seq)
        else:
            future = manager.submit_prompt(seq, return_structure=True)
        result = await _await_manager_future(future)
        if "structure" not in result:
            logger.error("Structure request did not return structure payload.")
            raise HTTPException(status_code=500, detail="Invalid structure response")
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Unexpected error: %s", e)
        logger.error("Traceback:\n%s", traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    from dotenv import load_dotenv
    load_dotenv()
    from os import getenv
    server_port=int(getenv("SERVER_PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=server_port)
