"""PyInstaller entry point; keep imports absolute in the frozen executable."""

if __name__ == "__main__":
    try:
        from openreel.studio.desktop import main

        main()
    except Exception:
        # Imports can fail before the application logger starts. Keep a useful
        # error file instead of an invisible windowed-process failure.
        import os
        import sys
        import traceback
        from pathlib import Path

        default_log = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "OpenReelJP/logs/startup-error.log"
        log = Path(os.environ.get("OPENREEL_JP_STARTUP_LOG", str(default_log)))
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(traceback.format_exc(), encoding="utf-8")
        except OSError:
            pass
        automated = any(value in sys.argv for value in ("--no-browser", "--runtime-check", "--download-worker"))
        if os.name == "nt" and not automated:
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                None,
                "起動に必要なファイルを読み込めませんでした。ZIPをすべて展開して開き直してください。\n"
                f"詳しい記録: {log}",
                "OpenReel JP", 0x10,
            )
        raise SystemExit(1) from None
