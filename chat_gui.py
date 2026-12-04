"""Local web-based Chat & Completion GUI server for testing the trained SLM."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import webbrowser

from generate import (
    encode_prompt_ids,
    iter_generate_tokens,
    load_model_and_tokenizer,
)

BASE_DIR = Path(__file__).resolve().parent
UI_HTML_PATH = BASE_DIR / "chat_ui.html"


class SLMRuntime:
    """Thread-safe container holding the loaded SLM model, tokenizer, and metadata."""

    def __init__(self, checkpoint_path: Path, tokenizer_path: Path) -> None:
        self.lock = threading.Lock()
        self.tokenizer_path = tokenizer_path
        self.checkpoints_dir = (BASE_DIR / "checkpoints").resolve()
        self._load(checkpoint_path)

    def _load(self, checkpoint_path: Path) -> None:
        (
            self.model,
            self.tokenizer,
            self.cfg,
            checkpoint,
            self.device,
            self.checkpoint_path,
        ) = load_model_and_tokenizer(checkpoint_path, self.tokenizer_path)
        self.step = checkpoint.get("step", "?")
        self.best_val_loss = checkpoint.get("best_val_loss")
        self.param_count = self.model.count_parameters(trainable_only=True)

    def list_checkpoints(self) -> list[str]:
        if not self.checkpoints_dir.exists():
            return []
        files = sorted(self.checkpoints_dir.glob("*.pt"))
        return [str(p.relative_to(BASE_DIR)).replace("\\", "/") for p in files]

    def switch_checkpoint(self, requested: str) -> dict:
        candidate = (BASE_DIR / requested).resolve()
        if not candidate.is_relative_to(self.checkpoints_dir) or candidate.suffix != ".pt":
            raise ValueError("Checkpoint path must be a .pt file inside checkpoints/.")
        if not candidate.exists():
            raise FileNotFoundError(f"Checkpoint not found: {requested}")
        with self.lock:
            self._load(candidate)
            return self.status_payload()

    def status_payload(self) -> dict:
        try:
            ckpt_rel = str(self.checkpoint_path.resolve().relative_to(BASE_DIR)).replace("\\", "/")
        except ValueError:
            ckpt_rel = str(self.checkpoint_path).replace("\\", "/")
        return {
            "checkpoint": ckpt_rel,
            "step": self.step,
            "best_val_loss": round(float(self.best_val_loss), 4)
            if isinstance(self.best_val_loss, (int, float))
            else None,
            "device": str(self.device),
            "params": self.param_count,
            "max_seq_len": self.cfg.model.max_seq_len,
            "vocab_size": self.cfg.model.vocab_size,
            "available_checkpoints": self.list_checkpoints(),
        }


def build_prompt(messages: list[dict], mode: str) -> str:
    """Construct raw prompt text from UI messages for either completion or multi-turn mode."""
    cleaned = [
        str(msg.get("content", "")).strip()
        for msg in messages
        if str(msg.get("content", "")).strip()
    ]
    if not cleaned:
        return ""
    if mode == "chat":
        return "\n".join(cleaned)
    # Story / completion mode uses the latest user prompt directly
    for msg in reversed(messages):
        if msg.get("role") == "user" and str(msg.get("content", "")).strip():
            return str(msg["content"])
    return cleaned[-1]


def make_handler(runtime: SLMRuntime) -> type[BaseHTTPRequestHandler]:
    class ChatRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            # Keep terminal output focused on startup & errors
            return

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("Invalid or oversized JSON request body.")
            raw = self.rfile.read(length).decode("utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object.")
            return data

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                if not UI_HTML_PATH.exists():
                    self._send_json(
                        HTTPStatus.NOT_FOUND, {"error": f"Missing UI file: {UI_HTML_PATH}"}
                    )
                    return
                html_bytes = UI_HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path == "/api/status":
                with runtime.lock:
                    payload = runtime.status_payload()
                self._send_json(HTTPStatus.OK, payload)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path == "/api/checkpoint":
                try:
                    data = self._read_json_body()
                    ckpt = str(data.get("checkpoint", "")).strip()
                    payload = runtime.switch_checkpoint(ckpt)
                    self._send_json(HTTPStatus.OK, payload)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if self.path == "/api/generate":
                self._handle_generate()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def _send_sse(self, event_payload: dict) -> bool:
            data_bytes = f"data: {json.dumps(event_payload)}\n\n".encode("utf-8")
            frame = f"{len(data_bytes):x}\r\n".encode("ascii") + data_bytes + b"\r\n"
            try:
                self.wfile.write(frame)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        def _end_sse_stream(self) -> None:
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass

        def _handle_generate(self) -> None:
            try:
                data = self._read_json_body()
                messages = data.get("messages", [])
                if not isinstance(messages, list):
                    raise ValueError("`messages` must be a list.")
                mode = str(data.get("mode", "completion"))
                prompt = build_prompt(messages, mode=mode)
                max_new_tokens = max(1, min(512, int(data.get("max_new_tokens", 128))))
                temperature = max(0.0, min(2.0, float(data.get("temperature", 0.8))))
                top_k = max(0, min(500, int(data.get("top_k", 40))))
                top_p = max(0.0, min(1.0, float(data.get("top_p", 0.9))))
                raw_seed = data.get("seed")
                seed = int(raw_seed) if raw_seed not in (None, "") else None
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            cancel_event = threading.Event()
            t0 = time.perf_counter()

            with runtime.lock:
                try:
                    prompt_ids, _ = encode_prompt_ids(
                        runtime.tokenizer, prompt, runtime.cfg.data.endoftext_token
                    )
                    if not self._send_sse(
                        {
                            "type": "meta",
                            "prompt_tokens": len(prompt_ids),
                            "max_seq_len": runtime.cfg.model.max_seq_len,
                        }
                    ):
                        return

                    generated_tokens = 0
                    stop_reason = "length"
                    for delta, count, reason in iter_generate_tokens(
                        model=runtime.model,
                        tokenizer=runtime.tokenizer,
                        prompt=prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        eot_token=runtime.cfg.data.endoftext_token,
                        device=runtime.device,
                        seed=seed,
                        cancel_event=cancel_event,
                    ):
                        generated_tokens = count
                        if delta:
                            if not self._send_sse(
                                {
                                    "type": "token",
                                    "delta": delta,
                                    "generated_tokens": generated_tokens,
                                }
                            ):
                                cancel_event.set()
                                return
                        if reason is not None:
                            stop_reason = reason

                    elapsed = max(1e-6, time.perf_counter() - t0)
                    self._send_sse(
                        {
                            "type": "done",
                            "generated_tokens": generated_tokens,
                            "elapsed_sec": round(elapsed, 2),
                            "tokens_per_sec": round(generated_tokens / elapsed, 1),
                            "stop_reason": stop_reason,
                        }
                    )
                    self._end_sse_stream()
                except Exception as exc:
                    self._send_sse({"type": "error", "message": str(exc)})
                    self._end_sse_stream()

    return ChatRequestHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the local SLM Chat GUI server.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=BASE_DIR / "checkpoints" / "best.pt",
        help="Initial checkpoint to load (default: checkpoints/best.pt)",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=BASE_DIR / "data" / "tokenizer.json",
        help="Path to tokenizer JSON (default: data/tokenizer.json)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start server without automatically opening a web browser.",
    )
    return parser.parse_args()


def is_slm_gui_running(host: str, port: int) -> bool:
    """Return True if an existing SLM-Local Chat GUI server responds on host:port."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/status", timeout=1.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return isinstance(data, dict) and "available_checkpoints" in data
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return False


def main() -> None:
    args = parse_args()
    runtime = SLMRuntime(checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer)
    handler = make_handler(runtime)

    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        # On Windows, SO_REUSEADDR allows overlapping binds rather than port reuse
        allow_reuse_address = os.name != "nt"
        daemon_threads = True

    server = None
    bound_port = args.port
    for candidate_port in range(args.port, args.port + 11):
        try:
            server = ReusableThreadingHTTPServer((args.host, candidate_port), handler)
            bound_port = candidate_port
            break
        except OSError:
            if candidate_port == args.port and is_slm_gui_running(args.host, args.port):
                url = f"http://{args.host}:{args.port}"
                print(f"SLM Chat GUI is already running at {url}")
                if not args.no_browser:
                    webbrowser.open(url)
                return

    if server is None:
        raise RuntimeError(
            f"Could not bind any port in range {args.port}-{args.port + 10}."
        )

    url = f"http://{args.host}:{bound_port}"
    print(
        f"SLM Chat GUI running at {url}\n"
        f"Loaded {runtime.checkpoint_path} (step={runtime.step}, device={runtime.device}, "
        f"params={runtime.param_count:,})\nPress Ctrl+C to stop."
    )

    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SLM Chat GUI...")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
