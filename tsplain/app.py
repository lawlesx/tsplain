"""Point-and-click app: tsplain ui  (or: streamlit run tsplain/app.py)

Runs on your own machine; the data never leaves it (unless you turn on the optional
Claude reader, which sends only the request text and column names).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from tsplain import codegen, datasets, registry, runner
from tsplain.cli import parse_request
from tsplain.data import inspect, read_table
from tsplain.outline import SOURCE_LABELS, Outline

st.set_page_config(page_title="tsplain", layout="wide")
st.title("Plain-language time series models")
st.caption("Describe the model you want. Check the outline. Nothing runs until you confirm.")

ss = st.session_state

# ---------------------------------------------------------------- data
with st.sidebar:
    st.header("1. Data")
    choice = st.radio("Source", ["Sample", "Upload a file", "FRED series", "Path on this computer"], key="source_kind")
    data_path: Path | None = None
    try:
        if choice == "Sample":
            name = st.selectbox("Sample", list(datasets.SAMPLES), key="sample_name")
            st.caption(datasets.SAMPLES[name]["about"])
            st.caption(f"Try: {datasets.SAMPLES[name]['try']}")
            data_path = datasets.sample_path(name)
        elif choice == "Upload a file":
            up = st.file_uploader("CSV, Excel or Parquet", type=["csv", "tsv", "xlsx", "xls", "parquet"], key="upload")
            if up is not None:
                folder = Path(tempfile.gettempdir()) / "tsplain_uploads"
                folder.mkdir(exist_ok=True)
                data_path = folder / up.name
                data_path.write_bytes(up.getvalue())
        elif choice == "FRED series":
            ids = st.text_input("Series IDs or presets, comma-separated", "CPIAUCSL,FEDFUNDS", key="fred_ids")
            if st.button("Download (or use the saved copy)"):
                ss["fred_path"] = str(datasets.fetch_fred(ids))
            if ss.get("fred_path"):
                data_path = Path(ss["fred_path"])
        else:
            typed = st.text_input("File path", key="typed_path")
            if typed:
                data_path = datasets.resolve(typed)
    except Exception as exc:  # show data problems in plain words
        st.error(str(exc))
    if data_path is not None:
        info = inspect(data_path)
        st.success(info.describe())
        st.dataframe(read_table(data_path).tail(5), use_container_width=True)

if data_path is None:
    st.info("Pick or upload data in the sidebar to start.")
    st.stop()

# ---------------------------------------------------------------- request
st.header("2. What do you want to run?")
read_aloud = st.sidebar.toggle("Read the outline and results aloud", key="read_aloud",
                               help="Uses your computer's voice, or ElevenLabs if ELEVENLABS_API_KEY is set.")


def _speech(text: str, slot) -> None:
    """Play text aloud in the page when Read aloud is on."""
    if not read_aloud or not text:
        return
    try:
        from tsplain.voice import tts

        audio, mime = tts.get_voice().synthesize(text)
        if audio:
            slot.audio(audio, format=mime, autoplay=True)
    except Exception as exc:
        slot.caption(f"Couldn't read aloud: {exc}")


def _transcribe(clip) -> str | None:
    from tsplain.voice import transcribe

    folder = Path(tempfile.gettempdir()) / "tsplain_audio"
    folder.mkdir(exist_ok=True)
    path = folder / "clip.wav"
    path.write_bytes(clip.getvalue())
    try:
        return transcribe(path, columns=inspect(data_path).numeric_columns)
    except Exception as exc:
        st.error(f"Couldn't turn the recording into text: {exc}")
        return None


request = st.text_input("Request", placeholder=datasets.SAMPLES.get(ss.get("sample_name", ""), {}).get("try", ""), key="request")
spoken_clip = st.audio_input("Or say it", key="request_audio")
if spoken_clip is not None and ss.get("last_request_clip") != spoken_clip.file_id:
    ss["last_request_clip"] = spoken_clip.file_id
    heard = _transcribe(spoken_clip)
    if heard:
        st.caption(f'Heard: "{heard}"')
        request = heard
        ss["outline"] = Outline.create(heard, data_path, parse_request(heard, inspect(data_path)))
        ss.pop("result", None)
        ss.pop("error", None)
        ss["speak_outline"] = True
if st.button("Make the outline", type="primary") and request:
    ss["outline"] = Outline.create(request, data_path, parse_request(request, inspect(data_path)))
    ss.pop("result", None)
    ss.pop("error", None)
    ss["speak_outline"] = True

o: Outline | None = ss.get("outline")
if o is None or o.data_path != data_path:
    st.stop()

# ---------------------------------------------------------------- outline
st.header("3. Check the outline")
st.caption("Every value says where it came from. Change anything; numbers can always be typed.")


def _edit(name: str, value) -> None:
    try:
        o.set(name, value)
        ss.pop("result", None)
    except ValueError as exc:
        st.error(str(exc))


left, right = st.columns(2)
with left:
    keys = list(registry.REGISTRY)
    current = keys.index(o.model.value) if o.model.value in keys else None
    picked = st.selectbox("Model", keys, index=current, format_func=lambda k: registry.REGISTRY[k].name,
                          placeholder="Pick a model", key=f"model_{id(o)}")
    st.caption(SOURCE_LABELS.get(o.model.source, "") + (f": {o.model.note}" if o.model.note else ""))
    if picked and picked != o.model.value:
        _edit("model", picked)
        st.rerun()
    series = st.multiselect("Series", o.info.numeric_columns, default=o.series.value or [], key=f"series_{id(o)}_{o.model.value}")
    st.caption(SOURCE_LABELS.get(o.series.source, "") + (f": {o.series.note}" if o.series.note else ""))
    if series and series != o.series.value:
        _edit("series", ",".join(series))
    freq = st.text_input("Frequency (pandas code, or none)", o.frequency.value or "none", key=f"freq_{id(o)}")
    if (freq if freq != "none" else None) != o.frequency.value:
        _edit("frequency", freq)
    missing = st.selectbox("Missing values", ["interpolate", "drop"], index=["interpolate", "drop"].index(o.missing.value), key=f"miss_{id(o)}")
    if missing != o.missing.value:
        _edit("missing", missing)
    if o.spec:
        st.caption("Language: " + o.spec.pick_language()[1])

with right:
    spec = o.spec
    if spec:
        for p in spec.params:
            f = o.params[p.name]
            k = f"p_{id(o)}_{spec.key}_{p.name}"
            label = f"{p.label}  ·  {SOURCE_LABELS.get(f.source, f.source)}"
            if p.kind == "choice":
                val = st.selectbox(label, p.choices, index=p.choices.index(f.value) if f.value in p.choices else 0, key=k, help=p.help or None)
            elif p.kind == "bool":
                val = st.checkbox(label, value=bool(f.value), key=k, help=p.help or None)
            else:  # numbers are typed, so speech or parsing mistakes are easy to fix
                val = st.text_input(label, str(f.value), key=k, help=p.help or None)
            if str(val) != str(f.value):
                _edit(p.name, val)

change_clip = st.audio_input("Say a change, e.g. \"set the horizon to twelve\"", key=f"change_audio_{id(o)}")
if change_clip is not None and ss.get("last_change_clip") != change_clip.file_id:
    ss["last_change_clip"] = change_clip.file_id
    heard = _transcribe(change_clip)
    if heard:
        from tsplain.voice.spoken import interpret

        cmd = interpret(heard, o)
        st.caption(f'Heard: "{heard}"')
        if cmd.kind == "set":
            for name, value in cmd.edits:
                _edit(name, value)
            ss["speak_outline"] = True
            st.rerun()
        elif cmd.kind == "request":
            ss["outline"] = Outline.create(heard, data_path, parse_request(heard, inspect(data_path)))
            ss["speak_outline"] = True
            st.rerun()
        elif cmd.kind == "run":
            st.info("Press Confirm and run below to run it.")
        else:
            st.warning(cmd.message or "Say a change, or press Confirm and run.")

for note in o.notes:
    st.info(note)
problems = o.problems()
for p in problems:
    st.warning(p)

if ss.pop("speak_outline", False):
    from tsplain.voice.spoken import outline_speech

    _speech(outline_speech(o), st.empty())

with st.expander("Code that will run"):
    if spec:
        st.code(codegen.build(o), language="python")

# ---------------------------------------------------------------- run
st.header("4. Confirm and run")
if st.button("Confirm and run", type="primary", disabled=bool(problems)):
    try:
        o.confirm()
        with st.spinner("Running the model..."):
            ss["result"] = runner.run(o)
        ss.pop("error", None)
        ss["speak_result"] = True
    except (runner.RunFailed, runner.NotConfirmed, ValueError) as exc:
        ss["error"] = str(exc)
        ss.pop("result", None)

if ss.get("error"):
    st.error(ss["error"])
result = ss.get("result")
if result is not None:
    if result.from_cache:
        st.caption("Loaded from the cache: same data and settings as an earlier run.")
    for w in result.warnings:
        st.warning(w)
    if ss.pop("speak_result", False):
        from tsplain.voice.spoken import result_speech

        _speech(result_speech(result), st.empty())
    st.image(str(result.chart_path))
    if result.analysis is not None:
        a = result.analysis
        st.subheader("Quick analysis")
        st.markdown(f"**Why this model:** {a.why}")
        if a.fit:
            st.markdown("**How well it fits:** " + "; ".join(a.fit) + ".")
        for ok, text in a.checks:
            (st.success if ok else st.warning)(text)
        st.markdown("**What might fit better:** " + ("nothing obvious from these checks." if not a.better else ""))
        for b in a.better:
            st.markdown(f"- {b}")
        st.caption("Standard checks only, not a full diagnosis.")
    st.subheader("Forecast")
    st.dataframe(result.forecast, use_container_width=True)
    st.download_button("Download forecast.csv", result.forecast.to_csv(), "forecast.csv")
    with st.expander("Model summary", expanded=False):
        st.code(result.summary)
    with st.expander("Exact code that ran"):
        st.code(result.code, language="python")
        st.download_button("Download code.py", result.code, "code.py")
    st.caption(f"Saved to {result.run_dir}. Tweak any setting above and run again.")
