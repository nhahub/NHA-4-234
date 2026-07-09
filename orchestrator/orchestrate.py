"""
orchestrate.py — Silentia Pipeline Orchestrator

Runs the full Silentia pipeline:

  Phase 1 (parallel):    Vision ──► gender label
                         SLR    ──► sign text

  Phase 2 (sequential):  LLM    ──► corrected text   (after SLR)

  Phase 3 (sequential):  TTS    ──► audio file       (after LLM + Vision)

Each component runs as a *subprocess* with its own .venv so no shared
virtual environment is required.  No existing component code is modified.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import yaml

from schemas import (
    PipelineInput,
    PipelineResult,
    ProcessingMode,
    SLRMode,
    StageResult,
)


class SilentiaOrchestrator:
    """Orchestrates the 4-component Silentia pipeline via subprocess calls."""

    def __init__(self, config_path: str = "config.yaml"):
        self._config_path = os.path.abspath(config_path)
        self._config_dir = os.path.dirname(self._config_path)
        self._cfg = self._load_config()
        self._tmp_dir = os.path.join(self._config_dir, "tmp")
        os.makedirs(self._tmp_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------

    def _load_config(self) -> dict:
        with open(self._config_path) as f:
            return yaml.safe_load(f)

    def _resolve(self, *parts: str) -> str:
        """Resolve path(s) relative to the config file's directory."""
        return os.path.normpath(os.path.join(self._config_dir, *parts))

    def _python(self, comp: str) -> str:
        """Return the path to the component's venv python binary."""
        venv = self._cfg["components"][comp]["venv"]
        venv_path = self._resolve(venv)
        if os.name == "nt":
            return os.path.join(venv_path, "Scripts", "python.exe")
        return os.path.join(venv_path, "bin", "python")

    def _timeout(self, comp: str) -> int:
        return self._cfg["timeouts_seconds"].get(comp, 300)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self, input_: PipelineInput) -> PipelineResult:
        start = time.time()

        # ---- Webcam mode: full real-time pipeline ----
        if input_.mode == ProcessingMode.WEBCAM:
            print(f"[orch] Starting real-time pipeline (webcam {input_.webcam_id})...")
            return self._run_realtime_pipeline(input_)

        # ---- File mode: sequential phases ----
        video_path = input_.video_path
        print(f"[orch] Phase 1 — Vision + SLR (parallel)")
        vision_res, slr_res = self._phase1_parallel(video_path, input_)

        if slr_res.status == "failed":
            return PipelineResult(
                success=False, vision=vision_res, slr=slr_res,
                llm=StageResult("skipped"), tts=StageResult("skipped"),
                error=f"SLR failed: {slr_res.error}",
            )

        print(f"[orch] Phase 2 — LLM (sequential)")
        llm_res = self._phase2_llm(slr_res, input_)

        print(f"[orch] Phase 3 — TTS (sequential)")
        tts_res = self._phase3_tts(vision_res, llm_res, input_)

        success = (
            vision_res.status == "completed"
            and slr_res.status == "completed"
            and llm_res.status in ("completed", "skipped")
            and tts_res.status in ("completed", "skipped")
        )

        return PipelineResult(
            success=success, vision=vision_res, slr=slr_res,
            llm=llm_res, tts=tts_res,
        )

    # ------------------------------------------------------------------
    # Phase 1 — parallel
    # ------------------------------------------------------------------

    def _phase1_parallel(self, video_path: str, input_: PipelineInput) -> Tuple[StageResult, StageResult]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            vf = pool.submit(self._run_vision, video_path, input_)
            sf = pool.submit(self._run_slr, video_path, input_)
            return vf.result(timeout=self._timeout("vision")), sf.result(timeout=self._timeout("slr"))

    def _run_vision(self, video_path: str, input_: PipelineInput) -> StageResult:
        t0 = time.time()
        c = self._cfg["components"]["vision"]
        out_path = os.path.join(self._tmp_dir, f"vision_{input_.session_id}.json")

        cmd = [
            self._python("vision"),
            c["script"],
            "--input", video_path,
            "--output", out_path,
            "--env", c.get("env", "development"),
        ]
        if c.get("config_path"):
            cmd += ["--config", self._resolve(c["config_path"])]

        print(f"[orch]   Vision: starting (loading models may take a moment)...")
        try:
            proc = subprocess.run(
                cmd, cwd=self._resolve(c["root"]),
                capture_output=True, text=True,
                timeout=self._timeout("vision"),
            )
            elapsed = (time.time() - t0) * 1000

            if proc.returncode != 0:
                return StageResult("failed", error=proc.stderr or f"exit {proc.returncode}")

            if not os.path.exists(out_path):
                return StageResult("failed", error="Vision output file not created")

            with open(out_path) as f:
                data = json.load(f)

            frames = data.get("frames", [])
            if frames:
                last = frames[-1]
                result = {
                    "label": last.get("label", "no_face"),
                    "confidence": last.get("confidence", 0.0),
                    "total_frames": len(frames),
                    "fps": data.get("metadata", {}).get("fps", 0),
                }
            else:
                result = {"label": "no_face", "confidence": 0.0, "total_frames": 0}

            print(f"[orch]   Vision: done ({elapsed/1000:.1f}s, label={result['label']})")
            return StageResult("completed", result=result, latency_ms=elapsed)

        except subprocess.TimeoutExpired:
            return StageResult("failed", error="Vision timed out")
        except Exception as e:
            return StageResult("failed", error=f"{type(e).__name__}: {e}")

    def _run_slr(self, video_path: str, input_: PipelineInput) -> StageResult:
        t0 = time.time()
        c = self._cfg["components"]["slr"]
        out_path = os.path.join(self._tmp_dir, f"slr_{input_.session_id}.json")
        adapter = os.path.join(self._config_dir, "adapters", "run_slr_adapter.py")

        print(f"[orch]   SLR: starting (loading models may take a moment)...")
        cmd = [
            self._python("slr"),
            adapter,
            "--video", video_path,
            "--checkpoint", self._resolve(c["checkpoint"]),
            "--output", out_path,
            "--device", c.get("device", "cpu"),
            "--component-root", self._resolve(c["root"]),
        ]
        if c.get("label_map"):
            cmd += ["--label-map", self._resolve(c["label_map"])]
        if c.get("models_dir"):
            cmd += ["--models-dir", self._resolve(c["models_dir"])]

        # SLR mode from config (overridable by PipelineInput)
        slr_mode = input_.slr_mode.value if hasattr(input_.slr_mode, "value") else input_.slr_mode
        cmd += ["--mode", slr_mode]

        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self._timeout("slr"),
            )
            elapsed = (time.time() - t0) * 1000

            if proc.returncode != 0:
                return StageResult("failed", error=proc.stderr or f"exit {proc.returncode}")

            if not os.path.exists(out_path):
                return StageResult("failed", error="SLR output file not created")

            with open(out_path) as f:
                data = json.load(f)

            if not data.get("success"):
                return StageResult("failed", error=data.get("error", "Unknown SLR error"))

            result = {
                "text": data.get("predicted_class") or data.get("sentence", ""),
                "confidence": data.get("confidence", 0.0),
                "top_k": data.get("top_k", []),
                "words": data.get("words", []),
            }
            print(f"[orch]   SLR: done ({elapsed/1000:.1f}s, text='{result['text']}')")
            return StageResult("completed", result=result, latency_ms=elapsed)

        except subprocess.TimeoutExpired:
            return StageResult("failed", error="SLR timed out")
        except Exception as e:
            return StageResult("failed", error=f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------------
    # Phase 2 — LLM (sequential after SLR)
    # ------------------------------------------------------------------

    def _phase2_llm(self, slr_res: StageResult, input_: PipelineInput) -> StageResult:
        if slr_res.status != "completed" or not slr_res.result:
            return StageResult("skipped", error="No SLR result")

        slr_text = (slr_res.result.get("text") or "").strip()
        if not slr_text:
            return StageResult("skipped", error="Empty SLR text")

        t0 = time.time()
        c = self._cfg["components"]["llm"]
        out_path = os.path.join(self._tmp_dir, f"llm_{input_.session_id}.txt")

        cmd = [
            self._python("llm"),
            c["script"],
            "--text", slr_text,
            "--output", out_path,
        ]

        try:
            proc = subprocess.run(
                cmd, cwd=self._resolve(c["root"]),
                capture_output=True, text=True,
                timeout=self._timeout("llm"),
            )
            elapsed = (time.time() - t0) * 1000

            if proc.returncode != 0:
                return StageResult("failed", error=proc.stderr or f"exit {proc.returncode}")

            if os.path.exists(out_path):
                with open(out_path) as f:
                    corrected = f.read().strip()
            else:
                corrected = proc.stdout.strip()

            return StageResult("completed", result={
                "corrected_text": corrected,
                "original_text": slr_text,
            }, latency_ms=elapsed)

        except subprocess.TimeoutExpired:
            return StageResult("failed", error="LLM timed out")
        except Exception as e:
            return StageResult("failed", error=f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------------
    # Phase 3 — TTS (sequential after LLM + Vision)
    # ------------------------------------------------------------------

    def _phase3_tts(self, vision_res: StageResult, llm_res: StageResult, input_: PipelineInput) -> StageResult:
        # Text to speak: prefer LLM output, fall back to empty
        if llm_res.status == "completed" and llm_res.result:
            text = (llm_res.result.get("corrected_text") or "").strip()
        else:
            text = ""

        if not text:
            return StageResult("skipped", error="No text to synthesize")

        # Gender from Vision
        gender = "unknown"
        if vision_res.status == "completed" and vision_res.result:
            label = vision_res.result.get("label", "no_face")
            if label in ("male", "female"):
                gender = label

        t0 = time.time()
        c = self._cfg["components"]["tts"]
        output_wav = os.path.join(
            self._resolve(c["root"]), "output",
            f"silentia_{input_.session_id}.wav",
        )
        os.makedirs(os.path.dirname(output_wav), exist_ok=True)

        cmd = [
            self._python("tts"),
            c["script"],
            "--text", text,
            "--gender", gender,
            "--mode", input_.tts_output_mode,
            "--output", output_wav,
            "--speed", str(input_.tts_speed),
            "--provider", "coqui",
        ]

        try:
            proc = subprocess.run(
                cmd, cwd=self._resolve(c["root"]),
                capture_output=True, text=True,
                timeout=self._timeout("tts"),
            )
            elapsed = (time.time() - t0) * 1000

            if proc.returncode != 0:
                return StageResult("failed", error=proc.stderr or f"exit {proc.returncode}")

            try:
                tts_data = json.loads(proc.stdout.strip())
            except (json.JSONDecodeError, ValueError):
                try:
                    import ast
                    parsed = ast.literal_eval(proc.stdout.strip())
                    if isinstance(parsed, dict):
                        tts_data = parsed
                    else:
                        tts_data = {"raw_output": proc.stdout.strip()}
                except Exception:
                    tts_data = {"raw_output": proc.stdout.strip()}

            return StageResult("completed", result={
                "audio_path": output_wav if os.path.exists(output_wav) else None,
                "text_spoken": text,
                "gender_used": gender,
                **tts_data,
            }, latency_ms=elapsed)

        except subprocess.TimeoutExpired:
            return StageResult("failed", error="TTS timed out")
        except Exception as e:
            return StageResult("failed", error=f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------------
    # Real-time webcam pipeline (Vision + SLR + LLM + TTS concurrent)
    # ------------------------------------------------------------------

    def _run_realtime_pipeline(self, input_: PipelineInput) -> PipelineResult:
        """Full real-time pipeline for webcam mode: captures video while running
        Vision and SLR inline on each frame.  Whenever SLR detects a complete
        sentence, LLM refinement and TTS synthesis are dispatched as background
        threads so the capture loop is never blocked."""
        out_path = os.path.join(self._tmp_dir, f"webcam_{input_.session_id}.mp4")

        # Add component paths so we can import inline
        vision_root = self._resolve(self._cfg["components"]["vision"]["root"])
        slr_root = self._resolve(self._cfg["components"]["slr"]["root"])
        sys.path.insert(0, vision_root)
        sys.path.insert(0, os.path.join(slr_root, "src"))

        # Import components (heavy deps loaded once)
        from engine.component import GenderDetectionComponent
        from inference import ContinuousSignRecognizer

        # ---- Initialize Vision ----
        print("[orch]   Loading Vision model...")
        vc = self._cfg["components"]["vision"]
        try:
            vision = GenderDetectionComponent.from_config(
                path=self._resolve(vc["config_path"]) if vc.get("config_path") else None,
                env=vc.get("env", "development"),
            )
        except Exception as e:
            print(f"[orch]   Vision init failed: {e}")
            return PipelineResult(False,
                StageResult("failed", error=f"Vision init: {e}"),
                StageResult("failed"), StageResult("skipped"), StageResult("skipped"),
                error=f"Vision init: {e}")

        # ---- Initialize SLR with real-time callbacks ----
        print("[orch]   Loading SLR model...")
        sc = self._cfg["components"]["slr"]
        all_words: list = []
        completed_sentences: list = []

        # Thread-safe shared state for background LLM+TTS
        llm_tts_results: list = []
        llm_tts_lock = threading.Lock()
        executor = ThreadPoolExecutor(max_workers=2)
        sentence_counter = itertools.count(start=1)
        capture_gender = "no_face"          # updated by Vision each frame, read by callback

        def _on_word(word: str, confidence: float) -> None:
            all_words.append({"word": word, "confidence": confidence})

        def _on_sentence_complete(sentence: str) -> None:
            completed_sentences.append(sentence)
            idx = next(sentence_counter)
            gender = capture_gender
            print(f"[orch]   Sentence #{idx}: \"{sentence}\" — dispatching LLM+TTS")
            executor.submit(
                self._process_realtime_sentence,
                sentence, gender, input_, idx,
                llm_tts_results, llm_tts_lock,
            )

        try:
            slr = ContinuousSignRecognizer(
                checkpoint_path=self._resolve(sc["checkpoint"]),
                label_map_path=self._resolve(sc["label_map"]) if sc.get("label_map") else None,
                models_dir=self._resolve(sc["models_dir"]),
                device=sc.get("device", "cpu"),
                on_word_recognized=_on_word,
                on_sentence_complete=_on_sentence_complete,
            )
            if not slr.ready:
                raise RuntimeError(slr.init_error)
        except Exception as e:
            print(f"[orch]   SLR init failed: {e}")
            return PipelineResult(False,
                StageResult("completed"),                   # vision loaded
                StageResult("failed", error=f"SLR init: {e}"),
                StageResult("skipped"), StageResult("skipped"),
                error=f"SLR init: {e}")

        print("[orch] Models loaded. Starting real-time capture+processing — press Q to stop...")

        # ---- Capture + process loop ----
        cap = cv2.VideoCapture(input_.webcam_id)
        if not cap.isOpened():
            print(f"[orch] ERROR: cannot open webcam {input_.webcam_id}", file=sys.stderr)
            return PipelineResult(False,
                StageResult("failed", error="Cannot open webcam"),
                StageResult("failed"), StageResult("skipped"), StageResult("skipped"),
                error="Cannot open webcam")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        start_time = time.time()
        frame_count = 0
        last_gender = "no_face"
        last_confidence = 0.0
        last_face_box = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            writer.write(frame)

            # ---- Vision ----
            vresult = vision.process_frame(frame, frame_count)
            frame_dict = vresult.to_dict()
            if frame_dict.get("label") in ("male", "female"):
                last_gender = frame_dict["label"]
                last_confidence = frame_dict.get("confidence", 0.0)
                capture_gender = last_gender   # visible to sentence callback
                bbox = frame_dict.get("face_bbox")
                if bbox:
                    last_face_box = (int(bbox["x1"]), int(bbox["y1"]), int(bbox["x2"]), int(bbox["y2"]))

            # Draw face bounding box + gender
            if last_face_box:
                x1, y1, x2, y2 = last_face_box
                color = (255, 180, 0) if last_gender == "male" else (255, 80, 120)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{last_gender.upper()}  {last_confidence:.0%}"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # ---- SLR ----
            slr.process_frame(frame)

            # ---- HUD overlay ----
            elapsed = time.time() - start_time
            lines = [
                f"Recording {elapsed:.0f}s — press Q to stop",
                f"Gender: {last_gender.upper()}  ({last_confidence:.0%})",
                f"Words: {'  '.join(w['word'] for w in all_words[-6:])}",
            ]
            if completed_sentences:
                lines.append(f"Sentences: {len(completed_sentences)} dispatched to LLM+TTS")
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (10, 30 + i * 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.imshow("Silentia — Real-time Pipeline (press Q to stop)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            frame_count += 1

        # ---- Cleanup ----
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        slr.flush()      # may trigger final on_sentence_complete
        slr.close()

        elapsed_total = time.time() - start_time
        print(f"[orch] Webcam capture -> {out_path} ({elapsed_total:.1f}s)")
        print(f"[orch] Waiting for background LLM+TTS tasks to finish...")

        # ---- Wait for all background tasks ----
        executor.shutdown(wait=True)

        # ---- Build combined results ----
        vision_res = StageResult("completed", result={
            "label": last_gender,
            "confidence": last_confidence,
            "total_frames": frame_count,
            "fps": fps,
        })

        slr_text = " ".join(w["word"] for w in all_words) if all_words else ""
        slr_res = StageResult("completed", result={
            "text": slr_text,
            "words": all_words,
        })

        with llm_tts_lock:
            all_corrected = [r["corrected_text"] for r in llm_tts_results if r.get("corrected_text")]
            tts_paths = [r["audio_path"] for r in llm_tts_results if r.get("audio_path")]

        final_text = " ".join(all_corrected) if all_corrected else ""
        last_audio = tts_paths[-1] if tts_paths else None

        llm_res = StageResult("completed" if all_corrected else "skipped", result={
            "corrected_text": final_text,
            "sentence_count": len(completed_sentences),
        })

        tts_res = StageResult("completed" if last_audio else "skipped", result={
            "audio_path": last_audio,
            "audio_count": len(tts_paths),
        })

        success = (
            vision_res.status == "completed"
            and slr_res.status == "completed"
            and llm_res.status in ("completed", "skipped")
            and tts_res.status in ("completed", "skipped")
        )

        return PipelineResult(
            success=success, vision=vision_res, slr=slr_res,
            llm=llm_res, tts=tts_res,
        )

    # ------------------------------------------------------------------
    # Background sentence processing (LLM + TTS for one sentence)
    # ------------------------------------------------------------------

    def _process_realtime_sentence(
        self, sentence: str, gender: str, input_: PipelineInput, idx: int,
        results_list: list, lock: threading.Lock,
    ) -> None:
        """Run LLM → TTS for a single sentence in a background thread.
        Uses subprocess calls so each component can use its own venv/dependencies."""
        t0 = time.time()
        session_id = input_.session_id

        # ---- LLM (subprocess) ----
        c = self._cfg["components"]["llm"]
        llm_out = os.path.join(self._tmp_dir, f"llm_realtime_{session_id}_{idx}.txt")

        cmd = [
            self._python("llm"),
            c["script"],
            "--text", sentence,
            "--output", llm_out,
        ]

        corrected = ""
        try:
            proc = subprocess.run(
                cmd, cwd=self._resolve(c["root"]),
                capture_output=True, text=True,
                timeout=self._timeout("llm"),
            )
            if proc.returncode == 0:
                if os.path.exists(llm_out):
                    with open(llm_out) as f:
                        corrected = f.read().strip()
                else:
                    corrected = proc.stdout.strip()
            else:
                print(f"[orch]   [sentence #{idx}] LLM error: {proc.stderr[:200]}")
        except subprocess.TimeoutExpired:
            print(f"[orch]   [sentence #{idx}] LLM timed out")
        except Exception as e:
            print(f"[orch]   [sentence #{idx}] LLM exception: {e}")

        # ---- TTS (subprocess) ----
        audio_path = None
        if corrected:
            c2 = self._cfg["components"]["tts"]
            audio_path = os.path.join(
                self._resolve(c2["root"]), "output",
                f"silentia_realtime_{session_id}_{idx}.wav",
            )
            os.makedirs(os.path.dirname(audio_path), exist_ok=True)

            cmd2 = [
                self._python("tts"),
                c2["script"],
                "--text", corrected,
                "--gender", gender,
                "--mode", input_.tts_output_mode,
                "--output", audio_path,
                "--speed", str(input_.tts_speed),
                "--provider", "coqui",
            ]

            try:
                proc2 = subprocess.run(
                    cmd2, cwd=self._resolve(c2["root"]),
                    capture_output=True, text=True,
                    timeout=self._timeout("tts"),
                )
                if proc2.returncode != 0:
                    print(f"[orch]   [sentence #{idx}] TTS error: {proc2.stderr[:200]}")
                    audio_path = None
            except subprocess.TimeoutExpired:
                print(f"[orch]   [sentence #{idx}] TTS timed out")
                audio_path = None
            except Exception as e:
                print(f"[orch]   [sentence #{idx}] TTS exception: {e}")
                audio_path = None

            if audio_path and not os.path.exists(audio_path):
                print(f"[orch]   [sentence #{idx}] TTS output not found")
                audio_path = None

        elapsed = (time.time() - t0) * 1000
        result = {
            "sentence_idx": idx,
            "original_text": sentence,
            "corrected_text": corrected,
            "audio_path": audio_path,
            "gender_used": gender,
            "latency_ms": elapsed,
        }

        with lock:
            results_list.append(result)

        print(f"[orch]   Sentence #{idx} done ({elapsed:.0f}ms) — \"{corrected[:60] or '(empty)'}\"")

    # ------------------------------------------------------------------
    # Cleanup / helpers
    # ------------------------------------------------------------------

    def cleanup(self, session_id: str):
        for f in Path(self._tmp_dir).glob(f"*_{session_id}.*"):
            f.unlink()

    @staticmethod
    def _fail_result(msg: str) -> PipelineResult:
        err = StageResult("failed", error=msg)
        skip = StageResult("skipped")
        return PipelineResult(False, err, skip, skip, skip, error=msg)


# ======================================================================
# CLI
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Silentia Pipeline Orchestrator"
    )
    parser.add_argument("--video", type=str, default=None,
                        help="Input video file path")
    parser.add_argument("--webcam", type=int, default=None, const=0, nargs="?",
                        help="Webcam device ID (capture then process)")
    parser.add_argument("--slr-mode", type=str, default=None,
                        choices=["single", "continuous"],
                        help="SLR mode (overrides config)")
    parser.add_argument("--duration", type=float, default=None,
                        help="Webcam capture duration (seconds)")
    parser.add_argument("--tts-mode", type=str, default="file",
                        choices=["file", "play"],
                        help="TTS output mode")
    parser.add_argument("--tts-speed", type=float, default=1.0,
                        help="TTS speech rate 0.5-2.0")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to orchestrator config.yaml")
    parser.add_argument("--cleanup", action="store_true",
                        help="Delete temp files after run")
    args = parser.parse_args()

    if args.video is None and args.webcam is None:
        parser.error("Provide --video PATH or --webcam [ID]")
    if args.video and args.webcam is not None:
        parser.error("Use --video or --webcam, not both")

    mode = ProcessingMode.WEBCAM if args.webcam is not None else ProcessingMode.FILE
    if args.slr_mode:
        slr_mode = SLRMode(args.slr_mode)
    else:
        slr_mode = SLRMode.CONTINUOUS if mode == ProcessingMode.WEBCAM else SLRMode.SINGLE

    pipe_input = PipelineInput(
        video_path=args.video,
        webcam_id=args.webcam if args.webcam is not None else 0,
        mode=mode,
        slr_mode=slr_mode,
        tts_output_mode=args.tts_mode,
        tts_speed=args.tts_speed,
        webcam_duration_sec=args.duration or 10.0,
    )

    orch = SilentiaOrchestrator(config_path=args.config)
    result = orch.run(pipe_input)

    print("\n" + "=" * 60)
    print("PIPELINE RESULT")
    print("=" * 60)
    print(json.dumps(result.to_dict(), indent=2))

    if args.cleanup:
        orch.cleanup(pipe_input.session_id)

    sys.exit(0 if result.success else 1)


if __name__ == "__main__":
    main()
