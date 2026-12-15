"""
YouTuber Sings - v9
Whole-song, multi-source phrase-window sentence mixer.

Main changes from v8:
- Uses the complete lyric sheet; no TARGET_LINES or eight-line limit.
- Aligns the complete lyric sequence against the vocals-only word transcript.
- Interpolates timings for lyric words Whisper missed.
- Searches all source recordings, using cached word transcripts.
- Searches short consecutive speech windows (1-5 words).
- Uses permissive phonetic/duration scoring instead of hard rejection thresholds.
- Greedily covers the complete song with the best available spoken clips.
- Writes a full preview WAV, report, and timing CSV; converts to MP3 if FFmpeg exists.

All audible source vocals are cut from the supplied recordings. This does not
synthesize or clone a voice. The output is an experimental sentence mix.
"""

from pathlib import Path
import csv
import difflib
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import warnings

import numpy as np
import librosa
import soundfile as sf
from faster_whisper import WhisperModel

try:
    from g2p_en import G2p
except Exception:
    G2p = None


# --------------------------- FILES / SETTINGS ---------------------------

KARAOKE = Path(r"C:\Users\reube\Downloads\Ashe - Stop The Wedding! (Karaoke Version) - Sing King.mp3")
REFERENCE_VOCALS = Path(r"C:\Users\reube\Downloads\Stop The Wedding  Ashe  Without Music  Vocals Only - No Music Girl.mp3")

SOURCE_FILES = [
    Path(r"C:\Users\reube\Downloads\OUTSMARTING A MIND READER....mp3"),
    Path(r"C:\Users\reube\Downloads\MOM STOLE MY VIDEO GAMES!!!.mp3"),
    Path(r"C:\Users\reube\Downloads\Minecraft ｜ I'M BACK IN PRISON!! ｜ Escapists 2 Custom Map.mp3"),
    Path(r"D:\I'm BACK and I'm Moving House in Minecraft.. (Part 24) - DanTDM.mp3"),
]

OUTPUT = Path(r"C:\Users\reube\Downloads\YouTuber Sings - Stop The Wedding.mp3")
WORK = Path(r"C:\Users\reube\Downloads\youtuber_sings_work")
CACHE = WORK / "transcripts"

SAMPLE_RATE = 22050
WHISPER_MODEL = "small.en"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

KARAOKE_VOCAL_OFFSET = 8.0
INSTRUMENTAL_GAIN = 0.92
VOCAL_GAIN = 1.10
MAX_SOURCE_WINDOW_WORDS = 5
MAX_TARGET_GROUP_WORDS = 4
MAX_CANDIDATE_REUSE = 5
WORD_PADDING = 0.025
MAX_PAUSE_INSIDE_WINDOW = 0.62
MIN_SOURCE_CLIP_SECONDS = 0.10
EDGE_FADE_SECONDS = 0.008

# Full user-supplied lyric sheet. Every line is processed, including repeats
# and the outro. Line breaks are retained for the report.
LYRICS = r"""
I found a secret note, burn after reading this
It's supernatural, the feeling's sinking in
This isn't cold feet, these aren't fireworks
The sky is menacing and that's an iceberg
He thinks he's velvet smooth
I've fallen for the act
I'm in the other room and seeing through the cracks
The voices in my head are screaming, no, don't
You don't have to waste your night
And wear your heart out
The warning signs are flashing now
Stop the wedding, ah-ah
Stop the wedding, ah-ah
Even though the table's set
The guests are waiting
You can burn the dress, and run away
Stop the wedding, ah-ah
Stop the wedding, ah-ah
You've been such a good girl
Talking like you should, girl
Keep avoiding disappointing in your white satin heels
But you know how you really feel
You don't have to waste your night
And wear your heart out
The warning signs are flashing now
Stop the wedding, ah-ah
Stop the wedding, ah-ah
Even though the table's set
The guests are waiting
You can burn the dress and run away
Stop the wedding, ah-ah
Stop the wedding, ah-ah
Stop the wedding
Stop the wedding
If your heart is dreading
Hands are sweating
While the sun is setting
You'll be getting out
Stop the wedding
Stop the wedding
If your heart is dreading
Hands are sweating
While the sun is setting
You'll be gettin' out
You don't have to waste your life
And wear your heart out
The warning signs are flashing now
Stop the wedding, ah-ah
Stop the wedding
Your heart was set on never breaking
You can burn the dress, and run away
Stop the wedding, ah-ah
Stop the wedding, ah-ah
Stop the wedding
Only you can stop the wedding, stop the wedding
Ah-ah, stop the wedding
Only you can, stop the wedding
""".strip()


# Supplemental manually corrected utterances from the v8 first-source setup.
# They are included in addition to Whisper's transcript, not instead of it.
MANUAL_SOURCE_UTTERANCES = [
    (8.00, 10.00, "You've grown too smart"),
    (10.00, 14.00, "And the reason is is that"),
    (14.00, 15.00, "I think"),
    (15.00, 19.00, "There's a hole in this arm"),
    (19.00, 21.00, "I've seen it"),
    (21.00, 22.00, "Let's go now"),
    (22.00, 24.00, "I think since he's small"),
    (24.00, 26.00, "He may fall into the sauce"),
    (26.00, 30.00, "Let's get a broom and clean the floor"),
    (30.00, 38.00, "In my tent"),
    (38.00, 44.00, "It's a boy's shirt right"),
    (44.00, 52.00, "Well"),
    (52.00, 54.00, "Now"),
    (54.00, 55.00, "The"),
    (55.00, 58.00, "Who guessed"),
    (58.00, 60.00, "Is it"),
    (60.00, 61.00, "Soft"),
    (67.00, 77.00, "I'll eat the puff puff"),
    (77.00, 82.00, "Into one piece"),
    (82.00, 84.00, "There's something"),
    (84.00, 86.00, "Yellow"),
    (86.00, 88.00, "Water"),
    (99.00, 101.00, "Yes"),
    (132.00, 135.00, "Did you want"),
    (135.00, 137.00, "To have"),
    (137.00, 140.00, "One funny"),
    (140.00, 142.00, "Dance"),
    (142.00, 145.00, "Yeah"),
    (145.00, 150.00, "That's useful"),
]


# ------------------------------ HELPERS ---------------------------------

def require_files():
    required = [KARAOKE, REFERENCE_VOCALS] + SOURCE_FILES
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        print("Missing input files:")
        for item in missing:
            print("  " + item)
        print("\nCheck the filenames and paths near the top of this script.")
        sys.exit(1)


def load_audio(path):
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return np.asarray(audio, dtype=np.float32)


def run_ffmpeg_loudness_measurement(ffmpeg, input_path, target_i=-16.0):
    """Measure integrated loudness and true peak using FFmpeg loudnorm."""
    result = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-i", str(input_path),
            "-af",
            f"loudnorm=I={target_i}:TP=-1.0:LRA=11:print_format=json",
            "-f", "null", "-"
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )

    # FFmpeg prints the loudnorm JSON report to stderr.
    matches = re.findall(
        r'\{\s*"input_i".*?\}',
        result.stderr,
        flags=re.DOTALL
    )
    if not matches:
        raise RuntimeError(
            "FFmpeg couldn't measure loudness:\n" + result.stderr[-3000:]
        )

    data = json.loads(matches[-1])
    return data


def normalise_vocals_to_reference(ffmpeg, raw_vocal_path,
                                  reference_path, output_path):
    """
    Compress the completed vocal track and match its integrated loudness
    to the reference vocals. The karaoke backing is not processed.
    """
    print("\nMeasuring reference-vocal loudness...")

    reference_stats = run_ffmpeg_loudness_measurement(
        ffmpeg, reference_path
    )
    target_loudness = float(reference_stats["input_i"])

    # Keep the target within a sensible range if the reference measurement
    # is unusually quiet or unusually loud.
    target_loudness = float(np.clip(target_loudness, -35.0, -8.0))

    print(f"  Reference integrated loudness: {target_loudness:.2f} LUFS")
    print("  Compressing and measuring the reconstructed vocals...")

    # This compressor reduces large level differences between source clips.
    compressor = (
        "acompressor="
        "threshold=0.125:"
        "ratio=3:"
        "attack=20:"
        "release=250:"
        "makeup=1:"
        "knee=2.828:"
        "link=average"
    )

    loudnorm_first_pass = (
        f"loudnorm=I={target_loudness}:"
        "TP=-1.0:"
        "LRA=11:"
        "print_format=json"
    )

    first_pass = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-i", str(raw_vocal_path),
            "-af", compressor + "," + loudnorm_first_pass,
            "-f", "null", "-"
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )

    matches = re.findall(
        r'\{\s*"input_i".*?\}',
        first_pass.stderr,
        flags=re.DOTALL
    )
    if not matches:
        raise RuntimeError(
            "FFmpeg couldn't measure the reconstructed vocals:\n"
            + first_pass.stderr[-3000:]
        )

    vocal_stats = json.loads(matches[-1])

    print("  Applying final loudness correction...")

    loudnorm_second_pass = (
        f"loudnorm=I={target_loudness}:"
        "TP=-1.0:"
        "LRA=11:"
        f"measured_I={vocal_stats['input_i']}:"
        f"measured_TP={vocal_stats['input_tp']}:"
        f"measured_LRA={vocal_stats['input_lra']}:"
        f"measured_thresh={vocal_stats['input_thresh']}:"
        f"offset={vocal_stats['target_offset']}:"
        "linear=false:"
        "print_format=summary"
    )

    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner",
            "-i", str(raw_vocal_path),
            "-af", compressor + "," + loudnorm_second_pass,
            "-ar", str(SAMPLE_RATE),
            "-ac", "1",
            "-c:a", "pcm_f32le",
            str(output_path)
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    print(f"  Target loudness: {target_loudness:.2f} LUFS")
    print("  True-peak ceiling: -1.0 dBTP")
    print(f"  Processed vocals: {output_path}")

    return output_path



def file_signature(path):
    st = path.stat()
    return {
        "path": str(path.resolve()),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }


def safe_cache_name(path):
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem)[:45]
    return stem + "_" + digest + ".json"


def clean_token(text):
    return re.sub(r"[^a-z']", "", text.lower())


def words_in(text):
    return re.findall(r"[a-z']+", text.lower())


def lyric_tokens():
    result = []
    for line_no, line in enumerate(LYRICS.splitlines()):
        for token in words_in(line):
            result.append({
                "text": clean_token(token),
                "line": line_no + 1,
                "line_text": line.strip(),
            })
    return result


def transcribe_words(model, path, cache_path, label):
    sig = file_signature(path)
    if cache_path.exists():
        try:
            obj = json.loads(cache_path.read_text(encoding="utf-8"))
            if obj.get("file") == sig and obj.get("words"):
                print(f"  Cached: {label} ({len(obj['words'])} words)")
                return obj["words"]
        except Exception:
            pass

    print(f"  Transcribing: {label} (this is cached for next time)...")
    segments, _ = model.transcribe(
        str(path),
        word_timestamps=True,
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=False,
    )
    words = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            token = clean_token(w.word)
            start, end = float(w.start), float(w.end)
            if token and end > start:
                words.append({"text": token, "start": start, "end": end})
    words.sort(key=lambda x: x["start"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"file": sig, "words": words}, indent=2),
        encoding="utf-8",
    )
    print(f"  Cached transcript: {len(words)} words")
    return words


def simple_phone_key(word):
    """Fallback sound-ish spelling when g2p-en/NLTK is unavailable."""
    w = clean_token(word)
    replacements = [
        ("tion", "shun"), ("sion", "zhun"), ("ough", "uf"),
        ("ph", "f"), ("ck", "k"), ("qu", "kw"), ("x", "ks"),
        ("c", "k"), ("q", "k"), ("z", "s"),
    ]
    for old, new in replacements:
        w = w.replace(old, new)
    w = re.sub(r"(.)\1+", r"\1", w)
    return w


def make_phone_function():
    g2p = None
    if G2p is not None:
        try:
            g2p = G2p()
        except Exception as exc:
            print(f"  G2P unavailable; using fallback phonetics ({exc})")

    cache = {}

    def phone_text(text):
        nonlocal g2p
        key = " ".join(words_in(text))
        if key in cache:
            return cache[key]
        pieces = []
        for word in words_in(key):
            phones = None
            if g2p is not None:
                try:
                    raw = g2p(word)
                    phones = "".join(
                        re.sub(r"\d", "", p)
                        for p in raw if re.fullmatch(r"[A-Z]+\d?", p)
                    ).lower()
                except Exception:
                    # If the NLTK model is missing, stop retrying G2P for
                    # every later word and use the built-in fallback instead.
                    g2p = None
                    phones = None
            if not phones:
                phones = simple_phone_key(word)
            pieces.append(phones)
        value = " ".join(pieces)
        cache[key] = value
        return value

    return phone_text


def text_distance(a, b):
    """Normalized edit distance with a fast SequenceMatcher fallback."""
    if not a or not b:
        return 1.0
    # Phonetic strings are short; SequenceMatcher is fast and robust enough.
    return 1.0 - difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def word_similarity(a, b):
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def align_lyrics_to_reference(target, reference_words, audio_duration=None):
    """
    Global token alignment. Exact/fuzzy transcript matches become timing
    anchors; lyric words absent from Whisper are interpolated between anchors.
    """
    n, m = len(target), len(reference_words)
    if not n or not m:
        raise RuntimeError("Cannot align lyrics: target or reference transcript is empty.")
    if audio_duration is None:
        audio_duration = float(reference_words[-1]["end"])

    # Needleman-Wunsch style dynamic programming.
    dp = np.full((n + 1, m + 1), 1e9, dtype=np.float32)
    back = np.zeros((n + 1, m + 1), dtype=np.uint8)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        dp[i, 0] = i * 0.88
        back[i, 0] = 1  # target token absent from transcript
    for j in range(1, m + 1):
        dp[0, j] = j * 0.58
        back[0, j] = 2  # extra transcript token

    for i in range(1, n + 1):
        tw = target[i - 1]["text"]
        for j in range(1, m + 1):
            rw = reference_words[j - 1]["text"]
            sim = word_similarity(tw, rw)
            if tw == rw:
                sub = 0.0
            elif sim >= 0.72:
                sub = 0.28 + (1.0 - sim) * 0.35
            else:
                sub = 0.96
            choices = (
                (dp[i - 1, j - 1] + sub, 0),
                (dp[i - 1, j] + 0.88, 1),
                (dp[i, j - 1] + 0.58, 2),
            )
            value, op = min(choices, key=lambda x: x[0])
            dp[i, j] = value
            back[i, j] = op

    mapping = {}
    i, j = n, m
    while i > 0 or j > 0:
        op = int(back[i, j])
        if i > 0 and j > 0 and op == 0:
            sim = word_similarity(target[i - 1]["text"], reference_words[j - 1]["text"])
            if sim >= 0.42:
                mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or op == 1):
            i -= 1
        else:
            j -= 1

    # Remove any non-monotonic/duplicate anchors defensively.
    anchors = []
    last_ref = -1
    for ti in sorted(mapping):
        rj = mapping[ti]
        if rj > last_ref:
            anchors.append((ti, rj))
            last_ref = rj

    times = [None] * n
    for ti, rj in anchors:
        rw = reference_words[rj]
        times[ti] = [float(rw["start"]), float(rw["end"])]

    def syllable_weight(word):
        w = re.sub(r"[^a-z]", "", word.lower())
        groups = re.findall(r"[aeiouy]+", w)
        return max(1, len(groups))

    # Fill leading missing tokens using a conservative average word duration.
    if anchors:
        first_t, first_r = anchors[0]
        first_start = float(reference_words[first_r]["start"])
        avg = float(np.median([
            max(0.08, x["end"] - x["start"]) for x in reference_words
        ]))
        missing = list(range(0, first_t))
        total_w = sum(syllable_weight(target[k]["text"]) for k in missing)
        cursor = max(0.0, first_start - avg * len(missing))
        for k in missing:
            d = avg * syllable_weight(target[k]["text"]) / max(1, total_w) * len(missing)
            times[k] = [cursor, cursor + d]
            cursor += d

    # Fill gaps between anchor words.
    for (left_t, left_r), (right_t, right_r) in zip(anchors, anchors[1:]):
        missing = list(range(left_t + 1, right_t))
        if not missing:
            continue
        left_edge = float(reference_words[left_r]["end"])
        right_edge = float(reference_words[right_r]["start"])
        if right_edge <= left_edge:
            right_edge = left_edge + 0.10 * (len(missing) + 1)
        weights = [syllable_weight(target[k]["text"]) for k in missing]
        total_w = sum(weights)
        available = max(0.04 * len(missing), right_edge - left_edge)
        cursor = left_edge
        for k, weight in zip(missing, weights):
            d = available * weight / max(1, total_w)
            times[k] = [cursor, cursor + d]
            cursor += d

    # Fill trailing missing tokens.
    if anchors:
        last_t, last_r = anchors[-1]
        cursor = float(reference_words[last_r]["end"])
        avg = float(np.median([
            max(0.08, x["end"] - x["start"]) for x in reference_words
        ]))
        trailing = list(range(last_t + 1, n))
        available = max(0.0, float(audio_duration) - cursor)
        weights = [syllable_weight(target[k]["text"]) for k in trailing]
        total_w = sum(weights) or 1
        for k, weight in zip(trailing, weights):
            d = available * weight / total_w if available > 0.05 * len(trailing) else avg * 0.5
            times[k] = [cursor, cursor + d]
            cursor += d
    else:
        # Last-resort timing if Whisper transcript could not be aligned.
        total_duration = float(audio_duration)
        weights = [syllable_weight(x["text"]) for x in target]
        total_w = sum(weights)
        cursor = 0.0
        for k, weight in enumerate(weights):
            d = total_duration * weight / total_w
            times[k] = [cursor, cursor + d]
            cursor += d

    # Clamp, enforce chronological order, and give every word a usable slot.
    duration = max(float(audio_duration), max(x["end"] for x in reference_words))
    previous_end = 0.0
    for k in range(n):
        start, end = times[k] if times[k] is not None else (previous_end, previous_end + 0.16)
        start = max(previous_end, min(float(start), duration))
        end = max(start + 0.055, float(end))
        end = min(duration, end) if duration > 0 else end
        if end <= start:
            end = start + 0.08
        times[k] = [start, end]
        previous_end = start  # permit a small amount of overlap in singing

    for k, item in enumerate(target):
        item["start"], item["end"] = times[k]

    return len(anchors)


def build_candidates(audio, words, source_id, phone_text):
    """Create consecutive spoken-word windows; keep only metadata, not audio copies."""
    candidates = []
    if not words:
        return candidates

    runs = []
    current = [words[0]]
    for word in words[1:]:
        if word["start"] - current[-1]["end"] > MAX_PAUSE_INSIDE_WINDOW:
            runs.append(current)
            current = [word]
        else:
            current.append(word)
    if current:
        runs.append(current)

    audio_duration = len(audio) / SAMPLE_RATE
    for run in runs:
        for i in range(len(run)):
            for count in range(1, MAX_SOURCE_WINDOW_WORDS + 1):
                j = i + count
                if j > len(run):
                    break
                first, last = run[i], run[j - 1]
                start = max(0.0, float(first["start"]) - WORD_PADDING)
                end = min(audio_duration, float(last["end"]) + WORD_PADDING)
                duration = end - start
                if duration < MIN_SOURCE_CLIP_SECONDS or duration > 5.5:
                    continue
                text = " ".join(w["text"] for w in run[i:j])
                candidates.append({
                    "text": text,
                    "start": start,
                    "end": end,
                    "duration": duration,
                    "phones": phone_text(text),
                    "word_count": count,
                    "source_id": source_id,
                    "used": 0,
                })
    return candidates


def add_manual_candidates(audio, source_id, phone_text):
    candidates = []
    audio_duration = len(audio) / SAMPLE_RATE
    for start, end, text in MANUAL_SOURCE_UTTERANCES:
        start = max(0.0, start - WORD_PADDING)
        end = min(audio_duration, end + WORD_PADDING)
        if end - start < MIN_SOURCE_CLIP_SECONDS:
            continue
        candidates.append({
            "text": text,
            "start": start,
            "end": end,
            "duration": end - start,
            "phones": phone_text(text),
            "word_count": len(words_in(text)),
            "source_id": source_id,
            "used": 0,
        })
    return candidates


def active_speech_rms(audio, frame_seconds=0.05):
    """Estimate a typical active-speech level, ignoring silent frames."""
    audio = np.asarray(audio, dtype=np.float32)
    frame = max(1, int(frame_seconds * SAMPLE_RATE))
    if len(audio) < frame:
        return float(np.sqrt(np.mean(audio * audio) + 1e-12)) if len(audio) else 0.0

    usable = len(audio) // frame * frame
    frames = audio[:usable].reshape(-1, frame)
    levels = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_level = float(np.max(levels)) if len(levels) else 0.0
    active = levels[levels > max(1e-4, peak_level * 0.05)]
    if not len(active):
        return 0.0
    return float(np.percentile(active, 70))


def boost_quiet_clip(clip, target_rms, max_boost=3.0):
    """Boost only quieter clips; leave already-loud clips unchanged."""
    current_rms = active_speech_rms(clip)
    if current_rms <= 1e-6 or target_rms <= 0:
        return clip, 1.0

    gain = min(max_boost, target_rms / current_rms)
    peak = float(np.max(np.abs(clip))) if len(clip) else 0.0
    if peak > 1e-8:
        gain = min(gain, 0.95 / peak)
    return np.asarray(clip * gain, dtype=np.float32), float(gain)


def fit_audio_clip(audio, wanted_samples):
    if wanted_samples <= 0 or len(audio) < 100:
        return np.zeros(max(0, wanted_samples), dtype=np.float32), 1.0

    rate = len(audio) / wanted_samples
    try:
        # No hard stretch-rate rejection: make the best possible fit.
        fitted = librosa.effects.time_stretch(
            np.asarray(audio, dtype=np.float32),
            rate=float(np.clip(rate, 0.20, 5.0)),
        )
    except Exception:
        # Fallback: direct resampling by interpolation, always produces a fit.
        old_x = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        new_x = np.linspace(0.0, 1.0, wanted_samples, endpoint=False)
        fitted = np.interp(new_x, old_x, audio).astype(np.float32)

    if len(fitted) > wanted_samples:
        fitted = fitted[:wanted_samples]
    elif len(fitted) < wanted_samples:
        fitted = np.pad(fitted, (0, wanted_samples - len(fitted)))

    fitted = np.asarray(fitted, dtype=np.float32)
    fade = min(int(EDGE_FADE_SECONDS * SAMPLE_RATE), len(fitted) // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        fitted[:fade] *= ramp
        fitted[-fade:] *= ramp[::-1]
    return fitted, rate


def choose_best(target_group, target_duration, candidates, phone_text):
    target_text = " ".join(x["text"] for x in target_group)
    target_phones = phone_text(target_text)
    target_count = len(target_group)
    ranked = []

    # Compare against every candidate length, with no phonetic cutoff.
    for c in candidates:
        if c["used"] >= MAX_CANDIDATE_REUSE:
            continue
        phonetic = text_distance(target_phones, c["phones"])
        ratio = c["duration"] / max(0.06, target_duration)
        duration_penalty = min(1.2, abs(math.log(max(0.03, ratio)))) * 0.075
        word_penalty = abs(c["word_count"] - target_count) * 0.035
        reuse_penalty = c["used"] * 0.11
        score = phonetic * 0.78 + duration_penalty + word_penalty + reuse_penalty
        ranked.append((score, phonetic, c, ratio))

    if not ranked:
        return None
    ranked.sort(key=lambda x: x[0])
    return ranked[0]


def main():
    require_files()
    WORK.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    print("Loading karaoke and reference vocals...")
    karaoke = load_audio(KARAOKE)
    reference = load_audio(REFERENCE_VOCALS)
    reference_speech_rms = active_speech_rms(reference)
    clip_level_target = reference_speech_rms * 0.72
    print(f"Reference active-vocal level target: {clip_level_target:.4f} RMS")

    print("\nLoading Whisper...")
    model = WhisperModel(
        WHISPER_MODEL,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
    )

    print("\nPreparing phonetic matching...")
    phone_text = make_phone_function()

    print("\nTranscribing/caching reference vocals...")
    # Reuse v8's reference cache when it matches the same file.
    ref_cache = CACHE / "reference_vocals_v8.json"
    ref_words = transcribe_words(model, REFERENCE_VOCALS, ref_cache, "reference vocals")
    if not ref_words:
        raise RuntimeError("Whisper found no words in the reference-vocal recording.")

    targets = lyric_tokens()
    anchor_count = align_lyrics_to_reference(targets, ref_words, len(reference) / SAMPLE_RATE)
    print(f"Aligned {anchor_count}/{len(targets)} lyric words to reference transcript.")
    print(f"Interpolated {len(targets) - anchor_count} missing/mismatched lyric timings.")

    print("\nPreparing source recordings:")
    source_audio = []
    candidates = []

    for source_id, path in enumerate(SOURCE_FILES):
        print(f"\nSource {source_id + 1}/{len(SOURCE_FILES)}: {path.name}")
        audio = load_audio(path)
        source_audio.append(audio)

        words = transcribe_words(
            model, path, CACHE / safe_cache_name(path), path.name
        )
        built = build_candidates(audio, words, source_id, phone_text)
        candidates.extend(built)
        print(f"  Consecutive speech windows: {len(built)}")

        if source_id == 0:
            manual = add_manual_candidates(audio, source_id, phone_text)
            candidates.extend(manual)
            print(f"  Additional manually corrected windows: {len(manual)}")

    print(f"\nTotal searchable speech windows: {len(candidates)}")
    if not candidates:
        raise RuntimeError("No source speech candidates were created.")

    # Make candidate lists small enough for repeated ranking, while retaining
    # all source files and all phrase lengths. No target-line count limit.
    vocal = np.zeros(len(reference), dtype=np.float32)
    report_lines = []
    csv_path = WORK / "phrase_timing_v9.csv"
    used_source_ids = set()

    # Process every lyric token from start to finish. At each position, try
    # groups of 1-4 adjacent lyric words and use whichever available spoken
    # sequence has the lowest combined phonetic/timing/reuse score.
    i = 0
    placed_groups = 0
    placed_words = 0
    match_rows = []
    while i < len(targets):
        best = None
        best_group = None
        best_start_index = i

        max_n = min(MAX_TARGET_GROUP_WORDS, len(targets) - i)
        for n in range(1, max_n + 1):
            group = targets[i:i+n]
            start = max(0.0, float(group[0]["start"]))
            end = max(start + 0.06, float(group[-1]["end"]))
            wanted_duration = end - start
            ranked = choose_best(group, wanted_duration, candidates, phone_text)
            if ranked is None:
                continue

            score, phonetic, candidate, ratio = ranked
            # Slight preference for matching a few words together when the
            # phonetic score is comparable; it sounds less like isolated cuts.
            adjusted_score = score - 0.025 * (n - 1)
            if best is None or adjusted_score < best[0]:
                best = (adjusted_score, score, phonetic, candidate, ratio, start, end)
                best_group = group

        if best is None or best_group is None:
            # This should only happen if the source transcript is empty.
            item = targets[i]
            report_lines.append(
                f"{i+1:04d}. {item['text']} | NO SOURCE CANDIDATE"
            )
            i += 1
            continue

        _, raw_score, phonetic, chosen, ratio, start, end = best
        a = max(0, int(start * SAMPLE_RATE))
        b = min(len(vocal), int(end * SAMPLE_RATE))
        if b <= a:
            i += len(best_group)
            continue

        src = source_audio[chosen["source_id"]]
        sa = max(0, int(chosen["start"] * SAMPLE_RATE))
        sb = min(len(src), int(chosen["end"] * SAMPLE_RATE))
        clip = src[sa:sb].copy()

        fitted, actual_rate = fit_audio_clip(clip, b - a)
        fitted, clip_gain = boost_quiet_clip(fitted, clip_level_target)
        vocal[a:b] += fitted * VOCAL_GAIN

        chosen["used"] += 1
        used_source_ids.add(chosen["source_id"])
        placed_groups += 1
        placed_words += len(best_group)

        target_text = " ".join(x["text"] for x in best_group)
        source_name = SOURCE_FILES[chosen["source_id"]].name
        match_rows.append([
            placed_groups, target_text, f"{start:.3f}", f"{end:.3f}",
            source_name, chosen["text"], f"{chosen['start']:.3f}",
            f"{chosen['end']:.3f}", f"{phonetic:.4f}",
            f"{ratio:.4f}", f"{actual_rate:.4f}", f"{clip_gain:.4f}", chosen["used"]
        ])
        report_lines.append(
            f"{placed_groups:04d}. {start:7.2f}-{end:7.2f}s | PLACED"
            f"\n  TARGET: {target_text}"
            f"\n  SOURCE: {chosen['text']}"
            f"\n  FILE: {source_name}"
            f"\n  SOURCE TIME: {chosen['start']:.2f}-{chosen['end']:.2f}s"
            f"\n  phonetic distance={phonetic:.3f}; duration ratio={ratio:.3f};"
            f" stretch rate={actual_rate:.3f}; reuse={chosen['used']}"
        )
        i += len(best_group)

        if placed_groups % 25 == 0:
            print(f"  Placed {placed_words}/{len(targets)} lyric words...")


    # Save the completed raw vocal track before mixing it with the karaoke.
    # Loudness processing happens AFTER every spoken clip has been assembled.
    raw_vocal_path = WORK / "YouTuber_Sings_raw_vocals_v9.wav"
    processed_vocal_path = WORK / "YouTuber_Sings_normalised_vocals_v9.wav"

    sf.write(raw_vocal_path, vocal, SAMPLE_RATE)

    ffmpeg = shutil.which("ffmpeg")
    processed_vocal = vocal

    if ffmpeg:
        try:
            normalise_vocals_to_reference(
                ffmpeg,
                raw_vocal_path,
                REFERENCE_VOCALS,
                processed_vocal_path,
            )
            processed_vocal, _ = librosa.load(
                str(processed_vocal_path),
                sr=SAMPLE_RATE,
                mono=True,
            )
            processed_vocal = np.asarray(processed_vocal, dtype=np.float32)

        except Exception as exc:
            print("\nWARNING: Vocal loudness processing failed.")
            print(f"Reason: {exc}")
            print("Using the original unprocessed vocal track instead.")
    else:
        print("\nWARNING: FFmpeg not found.")
        print("Using the original unprocessed vocal track.")

    # Mix karaoke first, then add the processed vocals at the original
    # reference-vocal position plus the known 8-second karaoke intro.
    offset = int(KARAOKE_VOCAL_OFFSET * SAMPLE_RATE)
    total = max(len(karaoke), offset + len(processed_vocal))
    mix = np.zeros(total, dtype=np.float32)

    mix[:len(karaoke)] += karaoke * INSTRUMENTAL_GAIN
    mix[offset:offset + len(processed_vocal)] += processed_vocal

    # Final safety protection against clipping in the combined mix.
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    if peak > 0.98:
        mix *= 0.98 / peak


    wav_path = WORK / "YouTuber_Sings_preview_v9.wav"
    report_path = WORK / "phrase_matches_v9.txt"
    lyrics_timing_path = WORK / "lyrics_timing_v9.csv"

    sf.write(wav_path, mix, SAMPLE_RATE)

    with lyrics_timing_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["word_number", "line_number", "word", "start", "end"])
        for k, item in enumerate(targets, 1):
            writer.writerow([
                k, item["line"], item["text"],
                f"{item['start']:.3f}", f"{item['end']:.3f}"
            ])

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "group_number", "target_text", "target_start", "target_end",
            "source_file", "source_text", "source_start", "source_end",
            "phonetic_distance", "duration_ratio", "stretch_rate", "clip_gain", "reuse_count"
        ])
        writer.writerows(match_rows)

    report_path.write_text(
        "v9 WHOLE-SONG MULTI-SOURCE REPORT\n"
        "All supplied lyric lines were processed; there is no TARGET_LINES cap.\n"
        "The lyric sheet supplied by the user is the source of truth.\n"
        "Reference word timings are Whisper anchors plus interpolation.\n"
        "No phonetic-distance or duration threshold rejects a candidate.\n"
        "Source transcripts are cached and reused while source files remain unchanged.\n"
        f"Karaoke intro offset: {KARAOKE_VOCAL_OFFSET:.2f}s\n"
        f"Lyric words: {len(targets)}\n"
        f"Reference timing anchors: {anchor_count}/{len(targets)}\n"
        f"Placed groups: {placed_groups}\n"
        f"Placed lyric words: {placed_words}/{len(targets)}\n"
        f"Source files used: {len(used_source_ids)}/{len(SOURCE_FILES)}\n\n"
        + "\n\n".join(report_lines)
        + "\n",
        encoding="utf-8",
    )

    print("\nV9 finished.")
    print(f"Preview WAV: {wav_path}")
    print(f"Match report: {report_path}")
    print(f"Lyric timing CSV: {lyrics_timing_path}")

    if ffmpeg:
        print("\nConverting preview to MP3...")
        try:
            subprocess.run(
                [
                    ffmpeg, "-y", "-i", str(wav_path),
                    "-codec:a", "libmp3lame", "-b:a", "320k", str(OUTPUT)
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"MP3: {OUTPUT}")
        except Exception as exc:
            print(f"MP3 conversion failed: {exc}")
            print(f'Run: ffmpeg -y -i "{wav_path}" -codec:a libmp3lame -b:a 320k "{OUTPUT}"')
    else:
        print("\nFFmpeg was not found. Convert manually with:")
        print(f'ffmpeg -y -i "{wav_path}" -codec:a libmp3lame -b:a 320k "{OUTPUT}"')

    print("\nKeep the transcripts folder; it contains the reusable Whisper caches.")
    print("The first run may take longer while uncached recordings are transcribed.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
