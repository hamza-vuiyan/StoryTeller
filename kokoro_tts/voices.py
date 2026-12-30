"""Display labels for the built-in Kokoro-82M voice packs.

The first character of each voice ID is Kokoro's language code. The UI uses
that convention to select the matching language pipeline for synthesis.
"""

VOICES = {
    # American English
    "American Female - Alloy": "af_alloy",
    "American Female - Aoede": "af_aoede",
    "American Female - Bella": "af_bella",
    "American Female - Heart": "af_heart",
    "American Female - Jessica": "af_jessica",
    "American Female - Kore": "af_kore",
    "American Female - Nicole": "af_nicole",
    "American Female - Nova": "af_nova",
    "American Female - River": "af_river",
    "American Female - Sarah": "af_sarah",
    "American Female - Sky": "af_sky",
    "American Male - Adam": "am_adam",
    "American Male - Echo": "am_echo",
    "American Male - Eric": "am_eric",
    "American Male - Fenrir": "am_fenrir",
    "American Male - Liam": "am_liam",
    "American Male - Michael": "am_michael",
    "American Male - Onyx": "am_onyx",
    "American Male - Puck": "am_puck",
    "American Male - Santa": "am_santa",

    # British English
    "British Female - Alice": "bf_alice",
    "British Female - Emma": "bf_emma",
    "British Female - Isabella": "bf_isabella",
    "British Female - Lily": "bf_lily",
    "British Male - Daniel": "bm_daniel",
    "British Male - Fable": "bm_fable",
    "British Male - George": "bm_george",
    "British Male - Lewis": "bm_lewis",

    # Spanish
    "Spanish Female - Dora": "ef_dora",
    "Spanish Male - Alex": "em_alex",
    "Spanish Male - Santa": "em_santa",

    # French
    "French Female - Siwis": "ff_siwis",

    # Hindi
    "Hindi Female - Alpha": "hf_alpha",
    "Hindi Female - Beta": "hf_beta",
    "Hindi Male - Omega": "hm_omega",
    "Hindi Male - Psi": "hm_psi",

    # Italian
    "Italian Female - Sara": "if_sara",
    "Italian Male - Nicola": "im_nicola",

    # Japanese
    "Japanese Female - Alpha": "jf_alpha",
    "Japanese Female - Gongitsune": "jf_gongitsune",
    "Japanese Female - Nezumi": "jf_nezumi",
    "Japanese Female - Tebukuro": "jf_tebukuro",
    "Japanese Male - Kumo": "jm_kumo",

    # Portuguese
    "Portuguese Female - Dora": "pf_dora",
    "Portuguese Male - Alex": "pm_alex",
    "Portuguese Male - Santa": "pm_santa",

    # Mandarin Chinese
    "Chinese Female - Xiaobei": "zf_xiaobei",
    "Chinese Female - Xiaoni": "zf_xiaoni",
    "Chinese Female - Xiaoxiao": "zf_xiaoxiao",
    "Chinese Female - Xiaoyi": "zf_xiaoyi",
    "Chinese Male - Yunjian": "zm_yunjian",
    "Chinese Male - Yunxi": "zm_yunxi",
    "Chinese Male - Yunxia": "zm_yunxia",
    "Chinese Male - Yunyang": "zm_yunyang",
}

# Official upstream trait markers. Kokoro does not publish descriptive tone
# labels for every voice, so the UI only shows these markers where available.
VOICE_TRAITS = {
    "af_heart": "❤️",
    "af_bella": "🔥",
    "af_nicole": "🎧",
}

VOICE_NAMES = {voice_id: name for name, voice_id in VOICES.items()}

DEFAULT_VOICE_ID = "am_adam"
STARTER_VOICE_IDS = ("am_adam", "af_heart")

LANGUAGE_LABELS = {
    "a": "American English",
    "b": "British English",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "j": "Japanese",
    "p": "Portuguese",
    "z": "Mandarin Chinese",
}


def language_code_for(voice_id):
    """Return the Kokoro language code used by a voice ID."""
    return voice_id[0] if voice_id else ""


def language_label_for(voice_id):
    """Return a human-readable language name for a voice ID."""
    code = language_code_for(voice_id)
    return LANGUAGE_LABELS.get(code, code)


def voice_label(display_name, voice_id):
    """Return the display label including any official voice trait marker."""
    trait = VOICE_TRAITS.get(voice_id)
    return f"{display_name} {trait}" if trait else display_name
