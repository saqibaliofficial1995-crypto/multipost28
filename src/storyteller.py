"""
Universal Production Storytelling / Commentary Engine for YouTube Shorts.
Each channel has its own unique voice, pitch signature, studio EQ, AND completely
unique visual caption style (font, layout mode, casing, box/outline, position,
highlight color, and watermark placement) loaded from `storytelling_profile.json`.
"""
import asyncio
import base64
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time

import requests

GEMINI_TTS_MODELS = [
    "gemini-2.5-flash-preview-tts",
    "gemini-3.8-flash-tts",
    "gemini-3.1-flash-tts-preview",
]

GEMINI_FALLBACK_VOICES = ["Aoede", "Vindemiatrix", "Sulafat", "Puck", "Charon"]

EDGE_FALLBACK_VOICES_FEMALE = [
    "en-US-AvaMultilingualNeural",
    "en-US-EmmaMultilingualNeural",
    "en-GB-SoniaNeural",
]

EDGE_FALLBACK_VOICES_MALE = [
    "en-US-AndrewMultilingualNeural",
    "en-US-BrianMultilingualNeural",
    "en-GB-RyanNeural",
]


def _probe_duration(file_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode("utf-8").strip()
        return float(out)
    except Exception:
        return 0.0


def _has_audio_stream(file_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=codec_type",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode("utf-8").strip()
        return bool(out)
    except Exception:
        return False


def _clean_script_for_tts(text):
    text = re.sub(r"\[[^\]]*\]", "", text or "")
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"[#*_`~\"']", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _load_profile():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    profile_path = os.path.join(repo_root, "storytelling_profile.json")
    if os.path.exists(profile_path):
        with open(profile_path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    return {"enabled": False}


def generate_storytelling_script(video_path, duration, metadata, profile, gemini_key=None, groq_key=None):
    existing = (metadata or {}).get("commentary_script", "")
    if isinstance(existing, str) and len(existing.split()) >= 10:
        return _clean_script_for_tts(existing)

    title = (metadata or {}).get("title", "")
    desc = (metadata or {}).get("description", "")
    ch_name = profile.get("name", "Creator")
    niche = profile.get("niche", "Engaging Short Stories")
    dur = float(duration) if (duration and duration > 2.5) else 15.0

    min_w = max(14, int(dur * 1.85))
    max_w = max(min_w + 6, min(115, int(dur * 2.45)))

    prompt = (
        f"You are writing a viral YouTube Shorts voiceover narration for the channel '{ch_name}' (niche: {niche}).\n"
        f"Video title context: {title}\n"
        f"Video summary context: {desc[:300]}\n"
        f"Look closely at these 3 frames from this {dur:.1f}-second video.\n"
        f"Write ONE original, natural, engaging English storytelling/commentary script between {min_w} and {max_w} words.\n"
        f"Rules:\n"
        f"- Start with an immediate hook about what is unfolding on screen.\n"
        f"- Add genuine commentary, emotion, or an interesting observation.\n"
        f"- End with a crisp complete closing sentence (must end with ., !, or ?).\n"
        f"- NEVER say 'In this video', 'Welcome back', or 'Subscribe'.\n"
        f"- Plain spoken English ONLY: NO quotes, NO emojis, NO hashtags, NO brackets."
    )

    gkey = gemini_key or os.environ.get("GEMINI_API_KEY", "").strip()
    grkey = groq_key or os.environ.get("GROQ_API_KEY", "").strip()

    if gkey:
        work = tempfile.mkdtemp(prefix="story_frames_")
        try:
            img_parts = []
            for frac in (0.18, 0.50, 0.82):
                ts = max(0.3, dur * frac)
                jp = os.path.join(work, f"f_{int(frac*100)}.jpg")
                subprocess.run(
                    ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", video_path, "-vframes", "1", "-vf", "scale=512:-1", "-q:v", "4", jp],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if os.path.exists(jp):
                    with open(jp, "rb") as fp:
                        img_parts.append({
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": base64.b64encode(fp.read()).decode("utf-8"),
                            }
                        })
            payload = {
                "contents": [{"parts": img_parts + [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.6, "maxOutputTokens": 260},
            }
            for model in ("gemini-flash-lite-latest", "gemini-flash-latest", "gemini-2.0-flash"):
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gkey}"
                try:
                    r = requests.post(url, json=payload, timeout=30)
                    if r.status_code == 200:
                        txt = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                        txt = _clean_script_for_tts(txt)
                        if len(txt.split()) >= 10:
                            if not txt.endswith((".", "!", "?")):
                                txt += "."
                            print(f"[storyteller] Script generated via Gemini ({model}, {len(txt.split())} words).", flush=True)
                            return txt
                except Exception:
                    continue
        finally:
            shutil.rmtree(work, ignore_errors=True)

    if grkey:
        try:
            res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {grkey}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.6,
                    "max_tokens": 220,
                },
                timeout=25,
            )
            if res.status_code == 200:
                txt = res.json()["choices"][0]["message"]["content"].strip()
                txt = _clean_script_for_tts(txt)
                if len(txt.split()) >= 10:
                    if not txt.endswith((".", "!", "?")):
                        txt += "."
                    print(f"[storyteller] Script generated via Groq fallback ({len(txt.split())} words).", flush=True)
                    return txt
        except Exception:
            pass

    base_hook = _clean_script_for_tts(title) or "this unforgettable moment"
    return f"Watch closely as {base_hook} unfolds right before your eyes. Sometimes the simplest moments turn out to be the most unforgettable of all."


def _synthesize_gemini_tts(text, out_wav, gemini_key, preferred_voice="Aoede", style_prompt=None):
    if not gemini_key:
        raise RuntimeError("No GEMINI_API_KEY available for Gemini Native TTS.")

    if not style_prompt:
        style_prompt = (
            "Read the following YouTube Shorts narration aloud in a natural, soft yet lively and expressive voice. "
            "Keep a crisp, upbeat, engaging conversational pace — warm, genuinely fascinated, and fun to listen to:"
        )

    full_prompt = f"{style_prompt}\n\n{text}"
    voices = [preferred_voice] + [v for v in GEMINI_FALLBACK_VOICES if v != preferred_voice]
    last_err = None

    for model in GEMINI_TTS_MODELS:
        for voice in voices:
            payload = {
                "contents": [{"parts": [{"text": full_prompt}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {"voiceName": voice}
                        }
                    },
                },
            }
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"

            for attempt in range(3):
                try:
                    res = requests.post(url, json=payload, timeout=60)
                except Exception as req_err:
                    last_err = f"{model}/{voice} request error: {req_err}"
                    time.sleep(2 + attempt * 2)
                    continue

                if res.status_code == 200:
                    try:
                        candidates = res.json().get("candidates", [])
                        part = candidates[0]["content"]["parts"][0]["inlineData"]
                        pcm_bytes = base64.b64decode(part["data"])
                        if len(pcm_bytes) < 2000:
                            raise ValueError("Returned PCM audio too small.")
                        pcm_path = out_wav + ".pcm"
                        with open(pcm_path, "wb") as f:
                            f.write(pcm_bytes)
                        subprocess.run(
                            ["ffmpeg", "-y", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", pcm_path, out_wav],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                        )
                        os.remove(pcm_path)
                        print(f"[storyteller] Gemini Native TTS OK: model={model}, voice={voice}", flush=True)
                        return f"gemini:{model}:{voice}"
                    except Exception as parse_err:
                        last_err = f"{model}/{voice} parse error: {parse_err}"
                        break
                elif res.status_code in (429, 500, 503):
                    last_err = f"{model}/{voice} HTTP {res.status_code}: {res.text[:160]}"
                    backoff = (3 * (attempt + 1)) + random.uniform(0.5, 1.5)
                    print(f"[storyteller] Transient {res.status_code} on {model}/{voice}, retrying in {backoff:.1f}s...", flush=True)
                    time.sleep(backoff)
                    continue
                else:
                    last_err = f"{model}/{voice} HTTP {res.status_code}: {res.text[:160]}"
                    print(f"[storyteller] Skipping {model}/{voice}: HTTP {res.status_code}", flush=True)
                    break
            if last_err and ("HTTP 404" in str(last_err) or "HTTP 403" in str(last_err)):
                break

    raise RuntimeError(f"Gemini Native TTS failed across models: {last_err}")


async def _synthesize_edge_fallback_async(text, out_mp3, voice):
    import edge_tts

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate="+0%",
        boundary="WordBoundary",
    )
    word_events = []
    with open(out_mp3, "wb") as f:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                f.write(chunk["data"])
            elif ctype == "WordBoundary":
                start_s = chunk["offset"] / 10_000_000.0
                dur_s = chunk["duration"] / 10_000_000.0
                word_events.append({
                    "word": chunk["text"],
                    "start": start_s,
                    "end": start_s + max(dur_s, 0.08),
                })
    return word_events


def _get_word_timestamps_groq(audio_path, groq_key):
    if not groq_key:
        return []
    try:
        with open(audio_path, "rb") as af:
            res = requests.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {groq_key}"},
                files={"file": (os.path.basename(audio_path), af, "audio/wav")},
                data={
                    "model": "whisper-large-v3-turbo",
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": "word",
                },
                timeout=30,
            )
        if res.status_code == 200:
            words = res.json().get("words", [])
            parsed = [
                {"word": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"])}
                for w in words
                if w.get("word", "").strip()
            ]
            if parsed:
                print(f"[storyteller] Whisper word sync OK ({len(parsed)} words).", flush=True)
                return parsed
    except Exception as e:
        print(f"[storyteller] Whisper sync warning ({e}), using proportional fallback.", flush=True)
    return []


def _proportional_word_timings(clean_text, vo_dur):
    words = clean_text.split()
    if not words or vo_dur <= 0:
        return []
    total_chars = sum(max(len(w), 1) for w in words) or 1
    cur = 0.0
    events = []
    for w in words:
        w_dur = vo_dur * (max(len(w), 1) / total_chars)
        events.append({"word": w, "start": cur, "end": cur + max(w_dur, 0.08)})
        cur += w_dur
    return events


def _fmt_ass_time(sec):
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _esc_ass(text):
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _apply_case(word, text_case):
    if text_case == "upper":
        return word.upper()
    elif text_case == "title":
        return word.capitalize()
    return word


def build_ass_subtitles(word_events, out_ass_path, video_duration, visual_cfg=None):
    """
    Renders genuinely distinct visual caption + watermark styles per channel!
    Supported `caption_mode` values:
      - 'karaoke_pop'       : 2-3 word chunks, active word pops + bright highlight
      - 'pill_box'          : Opaque/translucent dark pill background box (BorderStyle=3)
      - 'cinematic_phrase'  : Clean 4-5 word documentary subtitle phrase (no pop, smooth fade)
      - 'single_punch'      : Bold 1-2 word rapid punchy Shorts captions
      - 'italic_story'      : Warm serif italic storytelling phrase with soft drop shadow
      - 'clean_underline'   : Crisp modern subtitle with active word colored + underlined
    """
    vc = visual_cfg or {}
    mode = vc.get("caption_mode", "karaoke_pop")
    font_name = vc.get("font_name", "DejaVu Sans")
    font_size = int(vc.get("font_size", 58))
    primary_color = vc.get("primary_color", "&H00FFFFFF&")
    highlight_color = vc.get("highlight_color", "&H0000E5FF&")
    outline_color = vc.get("outline_color", "&H00000000&")
    back_color = vc.get("back_color", "&H90000000&")
    bold = -1 if vc.get("bold", True) else 0
    italic = -1 if vc.get("italic", False) else 0
    border_style = int(vc.get("border_style", 1))
    outline = int(vc.get("outline", 5))
    shadow = int(vc.get("shadow", 2))
    alignment = int(vc.get("alignment", 2))
    margin_v = int(vc.get("margin_v", 410))
    margin_lr = int(vc.get("margin_lr", 90))
    text_case = vc.get("text_case", "upper")
    words_per_chunk = int(vc.get("words_per_chunk", 3))
    max_chars = int(vc.get("max_chars", 22))

    # Watermark customization per channel
    watermark = vc.get("watermark", "")
    wm_font = vc.get("wm_font", font_name)
    wm_size = int(vc.get("wm_size", 30))
    wm_align = int(vc.get("wm_align", 8))
    wm_margin_v = int(vc.get("wm_margin_v", 120))
    wm_margin_lr = int(vc.get("wm_margin_lr", 55))
    wm_color = vc.get("wm_color", "&H66FFFFFF&")

    if mode == "pill_box":
        border_style = 3
        outline = max(outline, 10)
        shadow = 0
        if outline_color == "&H00000000&":
            outline_color = vc.get("box_color", "&H66101010&")
    elif mode == "italic_story":
        italic = -1
        bold = 0
        outline = min(outline, 3)
        shadow = max(shadow, 4)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{font_name},{font_size},{primary_color},{highlight_color},{outline_color},{back_color},{bold},{italic},0,0,100,100,1,0,{border_style},{outline},{shadow},{alignment},{margin_lr},{margin_lr},{margin_v},1
Style: Watermark,{wm_font},{wm_size},{wm_color},{wm_color},&H77000000&,&H00000000&,-1,0,0,0,100,100,1,0,1,2,1,{wm_align},{wm_margin_lr},{wm_margin_lr},{wm_margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    if watermark:
        wm_end = _fmt_ass_time(max(video_duration, 1.0))
        lines.append(f"Dialogue: 0,0:00:00.00,{wm_end},Watermark,,0,0,0,,{_esc_ass(watermark)}\n")

    # Build chunks according to channel's caption mode
    chunks = []
    current = []
    for ev in word_events:
        w = ev["word"].strip()
        cur_chars = sum(len(x["word"]) + 1 for x in current)
        if current and (cur_chars + len(w) > max_chars):
            chunks.append(current)
            current = []
        current.append(ev)
        ends_clause = w.endswith((".", "!", "?", ";", ","))
        if len(current) >= words_per_chunk or (ends_clause and len(current) >= max(1, words_per_chunk - 1)):
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)

    for chunk in chunks:
        chunk_start = chunk[0]["start"]
        chunk_end = chunk[-1]["end"]
        if video_duration and chunk_start >= video_duration:
            continue
        if video_duration and chunk_end > video_duration:
            chunk_end = video_duration

        if mode in ("cinematic_phrase", "italic_story"):
            # Smooth full-phrase subtitle with subtle fade (zero karaoke flashing — documentary look!)
            phrase = " ".join(_esc_ass(_apply_case(wev["word"], text_case)) for wev in chunk)
            lines.append(
                f"Dialogue: 1,{_fmt_ass_time(chunk_start)},{_fmt_ass_time(chunk_end)},Caption,,0,0,0,,{{\\fad(120,120)}}{phrase}\n"
            )
        elif mode == "single_punch":
            # Rapid punchy 1-2 word flash with pop-in scale
            phrase = " ".join(_esc_ass(_apply_case(wev["word"], text_case)) for wev in chunk)
            lines.append(
                f"Dialogue: 1,{_fmt_ass_time(chunk_start)},{_fmt_ass_time(chunk_end)},Caption,,0,0,0,,{{\\c{highlight_color}\\fscx92\\fscy92\\t(0,90,\\fscx104\\fscy104)}}{phrase}\n"
            )
        else:
            # Word-by-word active styling ('karaoke_pop', 'pill_box', 'clean_underline')
            for i, active_ev in enumerate(chunk):
                seg_start = active_ev["start"]
                seg_end = chunk[i + 1]["start"] if (i + 1) < len(chunk) else chunk_end
                if seg_end <= seg_start:
                    seg_end = seg_start + 0.08
                if video_duration and seg_start >= video_duration:
                    continue
                if video_duration and seg_end > video_duration:
                    seg_end = video_duration

                parts = []
                for j, wev in enumerate(chunk):
                    wtxt = _esc_ass(_apply_case(wev["word"], text_case))
                    if j == i:
                        if mode == "clean_underline":
                            parts.append("{\\c" + highlight_color + "\\u1}" + wtxt + "{\\c" + primary_color + "\\u0}")
                        elif mode == "pill_box":
                            parts.append("{\\c" + highlight_color + "}" + wtxt + "{\\c" + primary_color + "}")
                        else:
                            parts.append("{\\c" + highlight_color + "\\fscx108\\fscy108}" + wtxt + "{\\c" + primary_color + "\\fscx100\\fscy100}")
                    else:
                        parts.append(wtxt)

                dialogue_text = " ".join(parts)
                lines.append(
                    f"Dialogue: 1,{_fmt_ass_time(seg_start)},{_fmt_ass_time(seg_end)},Caption,,0,0,0,,{dialogue_text}\n"
                )

    with open(out_ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def apply_storytelling_edit(
    input_video_path,
    output_video_path,
    commentary_script,
    voice="Aoede",
    gender="Female",
    orig_audio_vol=0.16,
    vo_audio_vol=1.28,
    base_tempo=1.05,
    pitch_shift=1.0,
    studio_eq=True,
    visual_cfg=None,
    gemini_key=None,
    groq_key=None,
    style_prompt=None,
):
    clean_text = _clean_script_for_tts(commentary_script)
    if not clean_text:
        raise ValueError("Commentary script is empty.")

    video_duration = _probe_duration(input_video_path)
    if video_duration <= 0:
        raise RuntimeError(f"Could not probe input video duration: {input_video_path}")

    has_orig_audio = _has_audio_stream(input_video_path)
    work_dir = tempfile.mkdtemp(prefix="storyteller_")
    try:
        vo_audio = os.path.join(work_dir, "voiceover.wav")
        ass_path = os.path.join(work_dir, "captions.ass")

        used_voice = None
        word_events = []

        gkey = gemini_key or os.environ.get("GEMINI_API_KEY", "").strip()
        try:
            used_voice = _synthesize_gemini_tts(
                clean_text, vo_audio, gkey, preferred_voice=voice, style_prompt=style_prompt
            )
        except Exception as gem_err:
            print(f"[storyteller] Gemini TTS unavailable ({gem_err}), falling back to edge-tts...", flush=True)
            vo_audio = os.path.join(work_dir, "voiceover.mp3")
            edge_pool = EDGE_FALLBACK_VOICES_MALE if str(gender).lower() == "male" else EDGE_FALLBACK_VOICES_FEMALE
            for evoice in edge_pool:
                try:
                    word_events = asyncio.run(_synthesize_edge_fallback_async(clean_text, vo_audio, evoice))
                    if os.path.exists(vo_audio) and os.path.getsize(vo_audio) > 1000:
                        used_voice = f"edge:{evoice}"
                        break
                except Exception:
                    continue
            if not used_voice:
                raise RuntimeError("Both Gemini Native TTS and edge-tts failed.")

        vo_dur = _probe_duration(vo_audio)
        print(f"[storyteller] Raw VO duration: {vo_dur:.2f}s / Video: {video_duration:.2f}s ({used_voice})", flush=True)

        if not word_events:
            grkey = groq_key or os.environ.get("GROQ_API_KEY", "").strip()
            word_events = _get_word_timestamps_groq(vo_audio, grkey)
        if not word_events:
            word_events = _proportional_word_timings(clean_text, vo_dur)

        delay_s = 0.20
        avail = max(2.8, video_duration - 0.55)
        needed_tempo = (vo_dur / avail) if vo_dur > avail else 1.0
        tempo = max(float(base_tempo), needed_tempo)
        tempo = min(1.30, tempo)

        adj_words = [
            {
                "word": w["word"],
                "start": (w["start"] / tempo) + delay_s,
                "end": (w["end"] / tempo) + delay_s,
            }
            for w in word_events
        ]

        build_ass_subtitles(adj_words, ass_path, video_duration, visual_cfg=visual_cfg)

        os.makedirs(os.path.dirname(os.path.abspath(output_video_path)), exist_ok=True)

        vf = (
            "scale=1080:1920:force_original_aspect_ratio=decrease,"
            "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,"
            "setsar=1,"
            "eq=contrast=1.04:saturation=1.08,"
            "ass=captions.ass"
        )

        delay_ms = int(delay_s * 1000)
        vo_filters = ["aresample=24000"]
        p_shift = max(0.92, min(1.08, float(pitch_shift or 1.0)))
        if abs(p_shift - 1.0) > 0.002:
            new_sr = int(round(24000 * p_shift))
            vo_filters.append(f"asetrate={new_sr}")
            vo_filters.append("aresample=24000")
            eff_atempo = max(0.85, min(1.35, tempo / p_shift))
        else:
            eff_atempo = tempo

        if abs(eff_atempo - 1.0) > 0.005:
            vo_filters.append(f"atempo={eff_atempo:.4f}")

        if studio_eq:
            vo_filters.extend([
                "highpass=f=85",
                "equalizer=f=220:t=q:w=1.2:g=2.5",
                "equalizer=f=4800:t=q:w=1.5:g=2.0",
                "acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120",
            ])

        vo_filters.append(f"adelay={delay_ms}|{delay_ms}")
        vo_filters.append(f"volume={vo_audio_vol}")
        vo_chain = f"[1:a]{','.join(vo_filters)}[vo]"

        if has_orig_audio:
            af = (
                f"[0:a]volume={orig_audio_vol}[bg];"
                f"{vo_chain};"
                "[bg][vo]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
                "alimiter=limit=0.95[aout]"
            )
        else:
            af = f"{vo_chain};[vo]alimiter=limit=0.95[aout]"

        cmd = [
            "ffmpeg", "-y",
            "-i", os.path.abspath(input_video_path),
            "-i", os.path.abspath(vo_audio),
            "-filter_complex", f"[0:v]{vf}[vout];{af}",
            "-map", "[vout]",
            "-map", "[aout]",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-r", "30",
            "-c:a", "aac",
            "-b:a", "160k",
            "-t", f"{video_duration:.3f}",
            "-movflags", "+faststart",
            os.path.abspath(output_video_path),
        ]

        mode_label = (visual_cfg or {}).get("caption_mode", "karaoke_pop")
        print(f"[storyteller] Rendering Short ({video_duration:.1f}s, tempo={tempo:.2f}x, style={mode_label})...", flush=True)
        res = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg storytelling render failed:\n{res.stderr[-1500:]}")

        out_size = os.path.getsize(output_video_path)
        final_vo_dur = vo_dur / tempo
        print(
            f"[storyteller] Render complete! Voice={used_voice} | Style={mode_label} | VO={final_vo_dur:.1f}s | Output={out_size/1024/1024:.2f}MB",
            flush=True,
        )
        return {
            "output_path": output_video_path,
            "voice_used": used_voice,
            "voiceover_duration": final_vo_dur,
            "video_duration": video_duration,
            "word_count": len(adj_words),
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def narrate_and_caption_video(input_video_path, metadata=None, output_video_path=None):
    profile = _load_profile()
    if not profile.get("enabled", False):
        return input_video_path

    if not output_video_path:
        base, ext = os.path.splitext(input_video_path)
        output_video_path = f"{base}_narrated{ext or '.mp4'}"

    duration = _probe_duration(input_video_path)
    gkey = os.environ.get("GEMINI_API_KEY", "").strip()
    grkey = os.environ.get("GROQ_API_KEY", "").strip()

    script = generate_storytelling_script(
        input_video_path, duration, metadata or {}, profile, gemini_key=gkey, groq_key=grkey
    )
    print(f"[storyteller] Script: {script}", flush=True)

    visual_cfg = profile.get("visual", {})
    if "watermark" not in visual_cfg:
        visual_cfg["watermark"] = profile.get("watermark", "")
    if "highlight_color" not in visual_cfg:
        visual_cfg["highlight_color"] = profile.get("color", "&H0000E5FF&")

    info = apply_storytelling_edit(
        input_video_path=input_video_path,
        output_video_path=output_video_path,
        commentary_script=script,
        voice=profile.get("voice", "Aoede"),
        gender=profile.get("gender", "Female"),
        orig_audio_vol=float(profile.get("original_audio_volume", 0.16)),
        vo_audio_vol=float(profile.get("voiceover_volume", 1.28)),
        base_tempo=float(profile.get("tempo", 1.05)),
        pitch_shift=float(profile.get("pitch", 1.0)),
        studio_eq=bool(profile.get("studio_eq", True)),
        visual_cfg=visual_cfg,
        gemini_key=gkey,
        groq_key=grkey,
        style_prompt=profile.get("style"),
    )
    if isinstance(metadata, dict):
        metadata["commentary_script"] = script
        metadata["storytelling_voice"] = info.get("voice_used")
    return output_video_path
