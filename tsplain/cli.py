"""Command line: tsplain ask "forecast inflation with ARIMA(1,1,1) for 8 quarters" --data sample:us_macro_quarterly"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from . import codegen, config, datasets, registry, runner
from .data import inspect
from .outline import Outline

HELP_TEXT = """\
  name=value     change a setting, e.g. horizon=24, p=2, series=infl,tbilrate, model=var
                 (several at once with ;  e.g.  p=2; q=0)
  run            confirm the outline and run it (also: yes, go, confirm)
  show           show the outline again
  code           show the code that would run
  voice  (or v)  speak a change or a new request (needs a microphone; see tsplain voice)
  models         list the models
  help           this help
  q              quit
  anything else  is read as a new request on the same data
"""


def build_outline(request: str, data_source: str, parser_name: str = "auto", refresh: bool = False) -> Outline:
    path = datasets.resolve(data_source, refresh=refresh)
    info = inspect(path)
    parsed = parse_request(request, info, parser_name)
    return Outline.create(request, path, parsed)


def parse_request(request: str, info, parser_name: str = "auto"):
    from . import llm_parser, parser

    if parser_name == "claude" or (parser_name == "auto" and llm_parser.enabled()):
        try:
            return llm_parser.parse(request, info)
        except Exception as exc:  # fall back to the offline parser, and say so
            parsed = parser.parse(request, info)
            parsed.notes.append(f"Claude couldn't read the request ({exc}); used the offline parser instead.")
            return parsed
    return parser.parse(request, info)


def apply_settings(o: Outline, settings: list[str]) -> list[str]:
    messages = []
    for item in settings:
        for part in item.split(";"):
            if not part.strip():
                continue
            if "=" not in part:
                raise ValueError(f"'{part.strip()}': write name=value")
            name, value = part.split("=", 1)
            messages.append(o.set(name.strip(), value.strip()))
    return messages


class Speaker:
    """Reads text aloud when --speak is on; never stops the tool if speech fails."""

    def __init__(self, enabled: bool, provider: str | None = None):
        self.voice = None
        if enabled:
            from .voice import tts

            try:
                self.voice = tts.get_voice(provider)
            except Exception as exc:
                print(f"(speech is off: {exc})")

    def say(self, text: str) -> None:
        if self.voice is None or not text:
            return
        try:
            self.voice.speak(text)
        except Exception as exc:
            print(f"(couldn't speak: {exc})")
            self.voice = None


def _run_and_print(o: Outline, use_cache: bool, out: str | None, speaker: Speaker | None = None) -> bool:
    print("\nRunning...", flush=True)
    try:
        result = runner.run(o, use_cache=use_cache, out_dir=out)
    except runner.RunFailed as exc:
        print(f"\n{exc}\nNothing was saved. Change a setting and try again (type code to see what ran).")
        if speaker:
            speaker.say("The model failed. The reason is on screen.")
        return False
    print(result.report())
    if speaker:
        from .voice.spoken import result_speech

        speaker.say(result_speech(result))
    return True


def _show(o: Outline, speaker: Speaker | None) -> None:
    print(o.render())
    if speaker:
        from .voice.spoken import outline_speech

        speaker.say(outline_speech(o))


def listen(info, stt: str | None = None, audio: str | None = None) -> str:
    """Record (or read a file), transcribe and return the text."""
    from .voice import transcribe
    from .voice.record import record_until_enter

    path = audio or record_until_enter("Speak now. Press Enter when you're done.")
    print("Transcribing...", flush=True)
    text = transcribe(path, columns=info.numeric_columns if info else None, provider=stt)
    print(f'Heard: "{text}"')
    return text


def interactive(o: Outline, use_cache: bool, out: str | None, parser_name: str,
                speaker: Speaker | None = None, stt: str | None = None) -> int:
    _show(o, speaker)
    print("\nType name=value to change a setting, run to confirm, voice to speak, help for more.")
    while True:
        try:
            line = input("\ntsplain> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        low = line.lower()
        if low in {"voice", "v", "speak", "listen"}:
            from .voice.spoken import interpret

            try:
                heard = listen(o.info, stt)
            except Exception as exc:
                print(f"  {exc}")
                continue
            cmd = interpret(heard, o)
            if cmd.kind == "run":
                # Speech can be misheard, so a spoken "run" is checked once on the keyboard.
                answer = input("  Press Enter to run, or type anything to cancel: ").strip()
                if answer:
                    print("  Not run.")
                    continue
                line, low = "run", "run"
            elif cmd.kind == "quit":
                return 0
            elif cmd.kind == "show":
                line, low = "show", "show"
            elif cmd.kind == "set":
                line = "; ".join(f"{n}={v}" for n, v in cmd.edits)
                low = line.lower()
            elif cmd.kind == "request":
                line, low = heard, heard.lower()
            else:
                print(f"  {cmd.message}")
                if speaker:
                    speaker.say("Sorry, I didn't catch a setting there.")
                continue
        if low in {"q", "quit", "exit"}:
            return 0
        if low in {"help", "?"}:
            print(HELP_TEXT)
        elif low in {"show", "outline"}:
            _show(o, speaker)
        elif low == "code":
            print(codegen.build(o) if o.spec else "Pick a model first.")
        elif low == "models":
            print_models()
        elif low in {"run", "yes", "y", "go", "confirm", "ok"}:
            try:
                o.confirm()
            except ValueError as exc:
                print(exc)
                continue
            if _run_and_print(o, use_cache, out, speaker):
                print("\nTweak any setting and type run again, or q to quit.")
        elif "=" in line:
            try:
                for msg in apply_settings(o, [line]):
                    print(f"  set {msg}")
                _show(o, speaker)
            except ValueError as exc:
                print(f"  {exc}")
                if speaker:
                    speaker.say(str(exc))
        else:
            info = o.info
            o = Outline.create(line, o.data_path, parse_request(line, info, parser_name))
            _show(o, speaker)


def print_models() -> None:
    for spec in registry.MODELS:
        missing = spec.missing_packages()
        status = "ready" if not missing else f"needs {' '.join(missing.values())}: tsplain install {spec.key}"
        print(f"  {spec.key:<11} {spec.name:<42} {status}")
        print(f"  {'':<11} {spec.about}")
        print(f"  {'':<11} try: \"{spec.example}\"")


def cmd_ask(args) -> int:
    speaker = Speaker(args.speak, args.tts)
    try:
        request = args.request
        if args.audio or args.listen:
            info = inspect(datasets.resolve(args.data, refresh=args.refresh))
            request = listen(info, args.stt, args.audio)
        if not request:
            print("error: give a request, --audio FILE or --listen", file=sys.stderr)
            return 2
        o = build_outline(request, args.data, args.parser, args.refresh)
        if args.set:
            for msg in apply_settings(o, args.set):
                print(f"set {msg}")
    except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.yes:
        _show(o, speaker)
        try:
            o.confirm()
        except ValueError as exc:
            print(f"\n{exc}", file=sys.stderr)
            return 2
        return 0 if _run_and_print(o, not args.no_cache, args.out, speaker) else 1
    if not sys.stdin.isatty():
        print(o.render())
        print("\nNot run: confirm with --yes, or run without a pipe to edit the outline first.")
        return 0
    return interactive(o, not args.no_cache, args.out, args.parser, speaker, args.stt)


def cmd_models(args) -> int:
    print_models()
    return 0


def cmd_datasets(args) -> int:
    print("Bundled samples (use --data sample:<name>):")
    for name, meta in datasets.SAMPLES.items():
        print(f"  {name:<36} {meta['about']}")
        print(f"  {'':<36} try: \"{meta['try']}\"")
    print("\nFRED presets (use --data fred:<name> or any FRED series ID, comma-separated to combine):")
    for name, (sid, about) in datasets.FRED_PRESETS.items():
        print(f"  {name:<18} {sid:<16} {about}")
    cached = datasets.cached()
    if cached:
        print(f"\nAlready downloaded ({config.datasets_dir()}):")
        for p in cached:
            print(f"  {p.relative_to(config.datasets_dir())}")
    print("\nKaggle: --data kaggle:owner/dataset[/file.csv] (needs the kaggle CLI: uv sync --extra kaggle, and ~/.kaggle/kaggle.json)")
    return 0


def cmd_fetch(args) -> int:
    try:
        path = datasets.resolve(args.source, refresh=args.refresh)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    info = inspect(path)
    print(f"{path}\n{info.describe()}\nnumeric columns: {', '.join(info.numeric_columns)}")
    return 0


def install_command(packages: list[str]) -> list[str]:
    """uv when it's available (installs into the environment running tsplain), else pip."""
    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "--python", sys.executable, *packages]
    return [sys.executable, "-m", "pip", "install", *packages]


def cmd_install(args) -> int:
    spec = registry.find(args.model) or registry.REGISTRY.get(args.model)
    if spec is None:
        print(f"unknown model '{args.model}'", file=sys.stderr)
        return 2
    missing = spec.missing_packages()
    if not missing:
        print(f"{spec.name} is ready; nothing to install.")
        return 0
    cmd = install_command(list(missing.values()))
    print("This will run: " + " ".join(cmd))
    if not args.yes:
        answer = input("Install now? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Not installed.")
            return 1
    return subprocess.call(cmd)


def cmd_cache(args) -> int:
    root = config.home()
    if args.clear:
        for name in ("fits", "runs") + (("datasets",) if args.all else ()):
            shutil.rmtree(root / name, ignore_errors=True)
        print(f"Cleared fitted models and runs{' and downloads' if args.all else ''} in {root}")
        return 0
    for name in ("datasets", "fits", "runs"):
        folder = root / name
        files = [p for p in folder.rglob("*") if p.is_file()] if folder.exists() else []
        size = sum(p.stat().st_size for p in files)
        print(f"  {name:<9} {len(files):>5} files  {size / 1e6:8.1f} MB  {folder}")
    return 0


def cmd_voice(args) -> int:
    from .voice import stt, tts

    try:
        if args.say:
            get = tts.get_voice(args.tts)
            print(f"Speaking with: {get.name}")
            get.speak(args.say)
            return 0
        if args.transcribe:
            print(stt.transcribe(args.transcribe, provider=args.stt))
            return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    import importlib
    import os

    def have(mod):
        try:
            importlib.import_module(mod)
            return True
        except Exception:  # missing, or missing a system library such as PortAudio
            return False

    key = "set" if os.environ.get("ELEVENLABS_API_KEY") else "not set"
    print(f"Speech to text:  {stt.default_stt()}   (TSPLAIN_STT=whisper|elevenlabs)")
    print(f"Text to speech:  {tts.default_tts()}   (TSPLAIN_TTS=system|elevenlabs|off)")
    print(f"  faster-whisper (offline speech to text): {'installed' if have('faster_whisper') else 'missing: uv sync --extra voice'}")
    print(f"  pyttsx3 (offline voice):                 {'installed' if have('pyttsx3') else 'missing: uv sync --extra voice'}")
    print(f"  sounddevice (microphone):                {'installed' if have('sounddevice') else 'missing: uv sync --extra voice (Linux also: sudo apt install libportaudio2)'}")
    print(f"  ELEVENLABS_API_KEY:                      {key}")
    print(f"  Whisper models are saved in {config.home() / 'models' / 'whisper'}; ElevenLabs audio in {config.home() / 'voice'}")
    return 0


def cmd_ui(args) -> int:
    import importlib.util

    app = Path(__file__).with_name("app.py")
    if importlib.util.find_spec("streamlit") is None:
        print("The app needs Streamlit: uv sync --extra ui  (or: pip install 'tsplain[ui]')", file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "true",
                            "--server.address", args.host])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tsplain", description="Run time series models from a plain-language request.")
    sub = ap.add_subparsers(dest="command", required=True)

    a = sub.add_parser("ask", aliases=["run"], help="turn a request into an outline, edit it, confirm, run")
    a.add_argument("request", nargs="?", help='e.g. "forecast inflation with ARIMA(1,1,1) for 8 quarters"')
    a.add_argument("--audio", help="read the request from an audio file (wav, mp3, m4a...)")
    a.add_argument("--listen", "-l", action="store_true", help="speak the request into the microphone")
    a.add_argument("--speak", action="store_true", help="read the outline and results aloud")
    a.add_argument("--stt", help="speech to text: whisper (offline) or elevenlabs")
    a.add_argument("--tts", help="text to speech: system, elevenlabs or off")
    a.add_argument("--data", "-d", required=True, help="file path, sample:<name>, fred:<ID,...> or kaggle:<owner/dataset>")
    a.add_argument("--set", "-s", action="append", default=[], help="change a setting before showing the outline, e.g. --set horizon=24")
    a.add_argument("--yes", "-y", action="store_true", help="confirm the outline and run without asking (for scripts)")
    a.add_argument("--no-cache", action="store_true", help="refit even if the same run is cached")
    a.add_argument("--refresh", action="store_true", help="download FRED/Kaggle data again")
    a.add_argument("--out", help="folder for this run's outputs (default ~/.tsplain/runs/<time>-<model>)")
    a.add_argument("--parser", choices=["auto", "rules", "claude"], default="auto",
                   help="auto uses Claude only if TSPLAIN_PARSER=claude is set")
    a.set_defaults(func=cmd_ask)

    sub.add_parser("models", help="list models and whether they're installed").set_defaults(func=cmd_models)
    sub.add_parser("datasets", help="list sample data, FRED presets and downloads").set_defaults(func=cmd_datasets)

    f = sub.add_parser("fetch", help="download a dataset into the cache and describe it")
    f.add_argument("source")
    f.add_argument("--refresh", action="store_true")
    f.set_defaults(func=cmd_fetch)

    i = sub.add_parser("install", help="install the library a model needs (uses uv if available, else pip)")
    i.add_argument("model")
    i.add_argument("--yes", "-y", action="store_true")
    i.set_defaults(func=cmd_install)

    c = sub.add_parser("cache", help="show or clear cached fits, runs and downloads")
    c.add_argument("--clear", action="store_true", help="delete fitted models and run outputs")
    c.add_argument("--all", action="store_true", help="with --clear, also delete downloaded data")
    c.set_defaults(func=cmd_cache)

    v = sub.add_parser("voice", help="check speech setup, say a sentence, or transcribe a file")
    v.add_argument("--say", help="read this text aloud")
    v.add_argument("--transcribe", help="print what an audio file says")
    v.add_argument("--stt")
    v.add_argument("--tts")
    v.set_defaults(func=cmd_voice)

    u = sub.add_parser("ui", help="open the point-and-click app in your browser (needs streamlit)")
    u.add_argument("--host", default="localhost")
    u.set_defaults(func=cmd_ui)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
