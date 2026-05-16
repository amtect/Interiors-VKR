# Pipeline orchestrator — calls mask_processor, render_generator, inpainting in sequence

import os
import argparse
import httpx
import time
import json
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel


MASK_PROCESSOR_URL = os.getenv("MASK_PROCESSOR_URL", "http://mask_processor:8001")
RENDER_GENERATOR_URL = os.getenv("RENDER_GENERATOR_URL", "http://render_generator:8002")
INPAINTING_URL = os.getenv("INPAINTING_URL", "http://inpainting:8003")

TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "3600"))

app = FastAPI(title="Pipeline Orchestrator", version="2.0.0")


class PipelineRequest(BaseModel):
    base_name: Optional[str] = None
    prompt: Optional[str] = None
    csv_path: Optional[str] = None
    seed: Optional[int] = None


class StepResult(BaseModel):
    service: str
    success: bool
    result: dict
    duration: float


class PipelineResult(BaseModel):
    success: bool
    steps: list[StepResult]
    errors: list[str]

def call_service(url: str, endpoint: str, payload: dict) -> dict:
    with httpx.Client(timeout=TIMEOUT) as client:
        resp = client.post(f"{url}{endpoint}", json=payload)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"{endpoint} at {url} failed with {resp.status_code}: {resp.text}"
            ) from e
        return resp.json()
    
def check_health(url: str, name: str) -> bool:
    try:
        with httpx.Client(timeout=10) as client:
            r = client.get(f"{url}/health")
            return r.status_code == 200
    except Exception as e:
        print(f"[{name}] health check failed: {e}")
        return False


def wait_for_services(max_retries: int = 30, delay: int = 5):
    """Ждём, пока все три сервиса поднимутся."""
    services = [
        (MASK_PROCESSOR_URL, "mask_processor"),
        (RENDER_GENERATOR_URL, "render_generator"),
        (INPAINTING_URL, "inpainting"),
    ]

    for attempt in range(max_retries):
        ready = all(check_health(url, name) for url, name in services)
        if ready:
            print("All services ready.")
            return
        print(f"Waiting for services... ({attempt + 1}/{max_retries})")
        time.sleep(delay)

    raise RuntimeError("Services did not become ready in time")


def run_pipeline(
    base_name: Optional[str] = None,
    prompt: Optional[str] = None,
    csv_path: Optional[str] = None,
    seed: Optional[int] = None,
) -> PipelineResult:
    steps: list[StepResult] = []
    errors: list[str] = []
    success = True

    print("Step 1: Mask Processing")
    t0 = time.time()
    try:
        payload1: dict = {}
        if base_name:
            payload1["base_name"] = base_name

        result1 = call_service(MASK_PROCESSOR_URL, "/process", payload1)
        duration1 = time.time() - t0

        processed_masks = result1.get("canny_processing", {}).get("processed", 0)
        cleaned_semantic = result1.get("semantic_cleaning", {}).get("processed", 0)

        print(
            f"  Processed canny: {processed_masks}, "
            f"semantic: {cleaned_semantic} in {duration1:.1f}s"
        )

        color_errors = result1.get("color_validation", {}).get("errors", [])
        if color_errors:
            errors.extend([f"[mask_processor] {e}" for e in color_errors])

        steps.append(
            StepResult(
                service="mask_processor",
                success=True,
                result=result1,
                duration=duration1,
            )
        )
    except Exception as e:
        duration1 = time.time() - t0
        msg = f"[mask_processor] FAILED: {e}"
        errors.append(msg)
        steps.append(
            StepResult(
                service="mask_processor",
                success=False,
                result={},
                duration=duration1,
            )
        )
        print(f"  ERROR: {e}")
        return PipelineResult(success=False, steps=steps, errors=errors)

    print("Step 2: Render Generation")
    t0 = time.time()
    try:
        payload2: dict = {}
        if base_name:
            payload2["base_name"] = base_name
        if prompt:
            payload2["prompt"] = prompt
        if seed is not None:
            payload2["seed"] = seed

        result2 = call_service(RENDER_GENERATOR_URL, "/generate", payload2)
        duration2 = time.time() - t0

        generated = result2.get("generated", 0)
        print(f"  Generated: {generated} renders in {duration2:.1f}s")

        if result2.get("errors"):
            if isinstance(result2["errors"], dict):
                errors.extend(
                    [f"[render_generator] {k}: {v}" for k, v in result2["errors"].items()]
                )
            else:
                errors.extend([f"[render_generator] {e}" for e in result2["errors"]])

        step2_ok = generated > 0
        steps.append(
            StepResult(
                service="render_generator",
                success=step2_ok,
                result=result2,
                duration=duration2,
            )
        )
        if not step2_ok:
            print("  Render generator returned 0 renders, skipping inpainting")
            return PipelineResult(success=False, steps=steps, errors=errors)
    except Exception as e:
        duration2 = time.time() - t0
        msg = f"[render_generator] FAILED: {e}"
        errors.append(msg)
        steps.append(
            StepResult(
                service="render_generator",
                success=False,
                result={},
                duration=duration2,
            )
        )
        print(f"  ERROR: {e}")
        success = False
        return PipelineResult(success=False, steps=steps, errors=errors)

    print("Step 3: Inpainting")
    t0 = time.time()
    try:
        payload3: dict = {}
        if base_name:
            payload3["base_name"] = base_name
        if csv_path:
            payload3["csv_path"] = csv_path

        result3 = call_service(INPAINTING_URL, "/inpaint", payload3)
        duration3 = time.time() - t0

        processed_final = result3.get("processed", 0)
        print(f"  Final renders: {processed_final} in {duration3:.1f}s")

        if result3.get("errors"):
            if isinstance(result3["errors"], dict):
                errors.extend(
                    [f"[inpainting] {k}: {v}" for k, v in result3["errors"].items()]
                )
            else:
                errors.extend([f"[inpainting] {e}" for e in result3["errors"]])

        steps.append(
            StepResult(
                service="inpainting",
                success=True,
                result=result3,
                duration=duration3,
            )
        )
    except Exception as e:
        duration3 = time.time() - t0
        msg = f"[inpainting] FAILED: {e}"
        errors.append(msg)
        steps.append(
            StepResult(
                service="inpainting",
                success=False,
                result={},
                duration=duration3,
            )
        )
        print(f"  ERROR: {e}")
        success = False

    final_success = success and not any(not s.success for s in steps)
    print("Pipeline complete" if final_success else "Pipeline finished with errors")
    return PipelineResult(success=final_success, steps=steps, errors=errors)

@app.get("/health")
def health():
    return {"status": "ok", "service": "orchestrator"}


@app.get("/status")
def status():
    return {
        "mask_processor": check_health(MASK_PROCESSOR_URL, "mask_processor"),
        "render_generator": check_health(RENDER_GENERATOR_URL, "render_generator"),
        "inpainting": check_health(INPAINTING_URL, "inpainting"),
    }


@app.post("/run", response_model=PipelineResult)
def run(req: PipelineRequest = PipelineRequest()):
    return run_pipeline(
        base_name=req.base_name,
        prompt=req.prompt,
        csv_path=req.csv_path,
        seed=req.seed,
    )


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Interior render pipeline orchestrator")
    parser.add_argument("--base-name", help="Process single view by base_name")
    parser.add_argument("--prompt", help="Custom generation prompt")
    parser.add_argument("--csv", help="Path to colors CSV")
    parser.add_argument("--seed", type=int, help="Override seed for SDXL generation")
    parser.add_argument("--serve", action="store_true", help="Start as HTTP server")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.serve:
        uvicorn.run(app, host="0.0.0.0", port=args.port)
    else:
        wait_for_services()
        result = run_pipeline(
            base_name=args.base_name,
            prompt=args.prompt,
            csv_path=args.csv,
            seed=args.seed,
        )
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))