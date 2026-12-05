"""Windows-friendly launcher and scriptable Japanese workflow."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import webbrowser
from pathlib import Path

from .gemini_catalog import DEFAULT_GEMINI_MODEL


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openreel-jp", description="動画の内容から、筋の通るショートを作ります。")
    sub = parser.add_subparsers(dest="command")
    server = sub.add_parser("serve", help="日本語の操作画面を開く")
    server.add_argument("--port", type=int, default=8765)
    server.add_argument("--data-dir", type=Path, default=Path("openreel_jp_data"))
    server.add_argument("--no-browser", action="store_true")
    run = sub.add_parser("run", help="元動画を分析し、採用候補を書き出す")
    run.add_argument("source", help="動画ファイルのパス、またはYouTube動画URL")
    run.add_argument("--data-dir", type=Path, default=Path("openreel_jp_data"))
    run.add_argument("--settings", type=Path, help="StudioSettings形式のJSON")
    run.add_argument("--mode", choices=["visual", "speech", "mixed"], default="visual")
    run.add_argument("--structure", choices=["whole", "intro_conclusion", "highlights"], default="whole")
    run.add_argument("--model", default=os.environ.get("OPENREEL_JP_MODEL", DEFAULT_GEMINI_MODEL))
    run.add_argument("--max-seconds", type=float, default=60)
    run.add_argument("--clips", type=int, default=3)
    run.add_argument("--instructions", default="")
    run.add_argument("--analyze-only", action="store_true")
    run.add_argument("--skip-export-review", action="store_true")
    resume = sub.add_parser("resume", help="中断した作業を再開する")
    resume.add_argument("job_id")
    resume.add_argument("--data-dir", type=Path, default=Path("openreel_jp_data"))
    resume.add_argument("--max-model-calls", type=int, help="保存済み結果を保ち、API呼び出し上限を変更する（最大200）")
    resume.add_argument(
        "--model",
        help="Geminiモデルを明示変更。同じ動画・作業IDで必要な内容を確認し直します（累計呼出し数は保持）",
    )
    for command in (run, resume):
        command.add_argument(
            "--model-recovery", action=argparse.BooleanOptionalAction, default=None,
            help="Geminiの公式移行先を使い、404や再送後も続く503で対応Flashへ一度だけ切替（料金はモデルで変動）",
        )
    sub.add_parser("doctor", help="起動に必要な環境を確認する")
    return parser


async def run_job(args) -> int:
    from openreel.studio.jobs import JobManager
    from openreel.studio.models import StudioSettings

    manager = JobManager(args.data_dir)
    try:
        if args.command == "resume":
            job = manager.resume(
                args.job_id, max_model_calls=args.max_model_calls, model=args.model,
                gemini_model_recovery=getattr(args, "model_recovery", None),
            )
        else:
            data = (
                json.loads(args.settings.read_text(encoding="utf-8"))
                if args.settings
                else {
                    "mode": args.mode,
                    "structure": args.structure,
                    "model": args.model,
                    "max_seconds": args.max_seconds,
                    "max_clips": args.clips,
                    "instructions": args.instructions,
                    "review_export": not args.skip_export_review,
                }
            )
            settings = StudioSettings.model_validate(data)
            if getattr(args, "model_recovery", None) is not None:
                settings = settings.model_copy(update={"gemini_model_recovery": args.model_recovery})
            source = args.source
            job = (
                manager.create(settings, url=source)
                if source.startswith("https://")
                else manager.create(settings, source=source)
            )
        print(f"作業ID: {job['id']}", flush=True)
        last = ""
        while manager.active(job["id"]):
            if job["stage"] != last:
                last = job["stage"]
                print(last, flush=True)
            await asyncio.sleep(0.25)
        if job["status"] == "failed":
            print(job["error"], file=sys.stderr)
            return 1
        if args.command == "run" and not args.analyze_only and job["status"] == "ready":
            ids = [c["id"] for c in job["report"]["candidates"] if c["status"] == "accepted" and c["selected"]]
            if ids:
                manager.render(job["id"], ids)
                while manager.active(job["id"]):
                    if job["stage"] != last:
                        last = job["stage"]
                        print(last, flush=True)
                    await asyncio.sleep(0.25)
        print(f"状態: {job['status']}")
        print(f"保存先: {manager.store.job_dir(job['id'])}")
        if job.get("error"):
            print(job["error"], file=sys.stderr)
        return 1 if job["status"] == "failed" else 0
    finally:
        await manager.shutdown()


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    parser = arguments()
    args = parser.parse_args()
    if args.command is None:
        args = parser.parse_args(["serve"])
    if args.command == "doctor":
        import shutil

        print("Python:", sys.version.split()[0])
        for executable in ["ffmpeg", "ffprobe"]:
            print(executable + ":", "利用可能" if shutil.which(executable) else "未設定")
        print(
            "Gemini APIキー:",
            "設定済み"
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            else "画面で入力できます",
        )
        return
    if args.command == "serve":
        import uvicorn

        from openreel.studio.app import create_app

        if not 1024 <= args.port <= 65535:
            parser.error("ポート番号は1024〜65535で指定してください。")
        app = create_app(args.data_dir)
        url = f"http://127.0.0.1:{args.port}"
        print(f"OpenReel JP: {url}", flush=True)
        print("ブラウザを閉じても処理は続きます。この起動ウィンドウを閉じると停止します。", flush=True)
        if not args.no_browser:
            timer = threading.Timer(1.2, lambda: webbrowser.open(url))
            timer.daemon = True
            timer.start()
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", access_log=False)
    else:
        try:
            raise SystemExit(asyncio.run(run_job(args)))
        except (ValueError, KeyError) as error:
            print(str(error), file=sys.stderr)
            raise SystemExit(2) from error
        except KeyboardInterrupt:
            print("停止しました。作業IDを指定して再開できます。", file=sys.stderr)
            raise SystemExit(130)


if __name__ == "__main__":
    main()
