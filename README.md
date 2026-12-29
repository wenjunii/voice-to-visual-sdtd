# Voice-to-Visual Pipeline for StreamDiffusionTD

A real-time bridge between spoken language and high-speed generative visuals. The project supports optimized local GPU Whisper, the original OpenAI Whisper runtime, and hosted transcription backends, then turns stable speech updates into SDXL prompts for **StreamDiffusionTD**.

## Features

- **Cultural Fusion Generation**: Fixed Prompt Template with live visual identity modes for Asian-American visuals, Black and Brown people visuals, or combined Asian + Black and Brown visuals.
- **Live Prompt Style Selection**: Switch between the original human figure focus and a general scene template with no central human figure.
- **Live Gender, Age & Visual Identity Selection**: Interactive keyboard and OSC controls toggle the subject's identity (Man/Woman, Young/Adult/Elder), prompt style, and visual representation mode. Visual changes immediately rebuild the active prompt without waiting for more speech.
- **Configurable Startup Controls**: Persist the initial gender, age, visual identity, prompt style, and language in `.env`, or override the complete profile for one run from the command line.
- **Stable Streaming Transcription**: Confirms the word prefix shared by consecutive hypotheses, reducing repeated text and prompt flicker.
- **Conservative Hallucination Filtering**: Removes standalone Whisper outro artifacts such as “thanks for watching” without discarding real sentences that merely contain similar words.
- **Rolling Scene Memory**: Removes overlap between audio segments and carries the newest subjects, places, and actions across prompt updates.
- **Reliable Scene Reset**: Clears buffered and queued speech and ignores older transcription results so a scene reset cannot be undone by work already in progress.
- **Live Transcription**: Selectable audio-to-text using optimized local GPU **faster-whisper**, the original local GPU **OpenAI Whisper**, online **Groq Whisper** translation, or an experimental Groq turbo + local CPU translation hybrid.
- **Multilingual Translation**: Automatically translates Chinese, Cantonese, Spanish, and other languages into English in real-time, allowing non-English speakers to control the visual engine seamlessly.
- **CPU Voice Activity Detection (VAD)**: Silero VAD keeps quiet phonemes, natural pauses, and audio pre-roll without consuming StreamDiffusion's GPU memory. Energy detection remains an automatic fallback.
- **Automatic Microphone Recovery**: Brief read glitches retry in place, repeated failures safely finalize buffered speech, and disconnected or unavailable devices reopen with capped exponential backoff.
- **Explicit Microphone Selection**: List available input devices and pin live capture and diagnostics to a specific PyAudio device index, or keep following the Windows system default.
- **Audio Source Adapters & WAV Replay**: Keeps microphone ownership outside the pipeline and can replay a recording through the real VAD, segmentation, scheduling, transcription, prompt, logging, and OSC path without audio hardware.
- **Bounded Audio Segments**: Long speech is split into configurable segments with overlap so words at a boundary are less likely to disappear.
- **Freshness-First Backpressure**: Final speech is prioritized in a bounded queue, obsolete partial snapshots are replaced, and the default overflow policy evicts the oldest pending final so visuals follow the newest spoken intent.
- **Transcription Age Limits and Cleanup**: Discards results that become too old during queueing or transcription and releases expired queued segments' transcript state for long-running sessions.
- **Retry-Aware Online Transcription**: Transient Groq and Google failures preserve final segments for bounded retries, respect valid Groq `Retry-After` hints, and fall back safely when retry delays are malformed or non-finite.
- **Isolated Backend Adapters**: Local Whisper, faster-whisper, Groq, hybrid translation, and Google each own their model or API contract, timing limits, and resource cleanup behind one runtime interface.
- **Backend Dependency Profiles**: Install only the shared bridge packages and the selected transcription backend instead of pulling every CUDA, cloud, translation, and visual runtime into one environment.
- **Offline-Safe SDXL Prompt Budgeting**: Uses both exact SDXL CLIP tokenizers when cached, then automatically falls back to a conservative network-free upper bound so tokenizer download or cache failures cannot silently produce oversized prompts.
- **Two-Way OSC Integration**: Sends prompts and runtime health to TouchDesigner on port 7000 and accepts live controls from TouchDesigner on port 7001.
- **Resilient OSC Output**: Isolates UDP send failures from audio and transcription, retries only the latest failed visual prompt with capped backoff, and exposes an in-memory publisher for deterministic protocol and replay tests.
- **Validated Runtime Configuration**: Types and checks environment settings before startup, reports every configuration problem together, and safely shows effective values with credentials redacted.
- **Instance-Scoped Runtime Settings**: Every pipeline uses its own immutable configuration for audio, VAD, scheduling, prompts, retries, and OSC, preventing settings from leaking between embedded or test instances.
- **Structured Session Logging**: Labels operational events by subsystem, captures latency/retry/reconnection metrics, optionally rotates JSON Lines log files, and redacts configured credentials.
- **Graceful Worker Shutdown**: Uses cooperative cancellation, owned non-daemon workers, interruptible retry waits, and ordered cleanup so backend and log resources stay open until audio and transcription stop.
- **Startup Diagnostics**: Checks CUDA, cuDNN, the microphone, packages, model and prompt-tokenizer caches, OSC input port, local credential presence, and `.env` Git-ignore status without printing secrets.

## Tech Stack

- **Transcription**: `faster-whisper` (recommended Small model on CUDA), `openai-whisper` (preserved local backend), Groq `whisper-large-v3` translation, Groq `whisper-large-v3-turbo` transcription with local Argos Translate, or `SpeechRecognition` with Google Speech Recognition (recognition-only experiment)
- **Optional LLM Prompt Refinement**: The standalone `orchestrator.py` command validates an ordered Ollama/Capriole fallback chain, bounds HTTP calls, validates responses, and sends the first usable prompt over resilient OSC. The latency-sensitive `transcriber.py` path continues to use fixed prompt templates and does not call an LLM.
- **Visual Engine**: StreamDiffusion (SDXL-Turbo/Lightning)
- **Bridge**: TouchDesigner via OSC output on port 7000 and control input on port 7001
- **Language**: Python 3.10+

## Fixed Prompt Strategy

The system keeps the original human-focused template and adds a second scene-focused template for moments when you want the visuals to describe a place, mood, or environment instead of centering a person.

Both original templates remain available as the high-detail variants. When a complete prompt would exceed SDXL's context window, the bridge automatically uses compact or minimal equivalents and retains the newest transcript details. Cached tokenizers provide exact counts across both SDXL text encoders. If they cannot load, conservative offline budgeting remains active instead of sending an unbounded prompt.

Human figure focus:

```text
A hyper-realistic photorealistic cinematic shot of {text} featuring a prominent {age} {gender}, 
{visual identity context}, 8k UHD, highly detailed...
```

General scene:

```text
A hyper-realistic photorealistic cinematic scene of {text}, {scene identity context},
environment-focused composition, no central human figure, no portrait framing, 8k UHD, highly detailed...
```

## Interactive Controls

Set a persistent startup profile with `DEFAULT_GENDER`, `DEFAULT_AGE`, `DEFAULT_VISUAL_MODE`, `DEFAULT_PROMPT_STYLE`, and `DEFAULT_LANGUAGE` in `.env`. The command-line equivalents override `.env` for one run. While `transcriber.py` is running, the following keyboard shortcuts and the OSC controls below can still adjust the active profile live:

| Category | Key | Action |
| :--- | :--- | :--- |
| **Gender** | `m` | Set focus to **Man** |
| | `w` | Set focus to **Woman** |
| | `n` | Set focus to **Neutral/Person** |
| **Age** | `1` | Set focus to **Young** |
| | `2` | Set focus to **Adult** |
| | `3` | Set focus to **Elderly** |
| **Visual Mode** | `d` | Use default **Asian-American** visuals |
| | `b` | Use **Black and Brown people** visuals |
| | `x` | Use **Asian + Black and Brown people** visuals |
| **Prompt Style** | `f` | Use original **Human Figure** focus |
| | `g` | Use **General Scene** focus with no central human figure |
| **Language** | `e` | Force **English** transcription |
| | `c` | Force **Chinese** (Mandarin/Cantonese) |
| | `s` | Force **Spanish** transcription |
| | `a` | **Auto-detect** language (Default) |

## Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/wenjunii/voice-to-visual-sdtd.git
    cd voice-to-visual-sdtd
    ```

2.  **Install the dependency profile for your transcription backend**:

    For a fresh Windows setup, `py -3.11 -m venv venv` creates a project environment. Substitute `& .\venv\Scripts\python.exe` for `python` in the PowerShell install commands below to put the dependencies in that environment.

    The existing command remains the recommended local NVIDIA setup and now delegates to the faster-whisper profile:

    ```bash
    python -m pip install -r requirements.txt
    ```

    Choose another profile when the project uses a different backend:

    | Backend | Install command | Notes |
    | :--- | :--- | :--- |
    | `faster_whisper` | `python -m pip install -r requirements/faster-whisper.txt` | Recommended local NVIDIA backend; pins the current CUDA 12/cuDNN 8 CTranslate2 setup |
    | `whisper` | `python -m pip install -r requirements/whisper.txt` | Original OpenAI Whisper local NVIDIA backend |
    | `groq` | `python -m pip install -r requirements/groq.txt` | Lightweight hosted translation; no local CUDA transcription runtime |
    | `groq_hybrid` | `python -m pip install -r requirements/groq-hybrid.txt` | Hosted transcription plus local Argos translation |
    | `google` | `python -m pip install -r requirements/google.txt` | Experimental recognition-only backend |

    Every backend profile includes `requirements/core.txt`, which contains the microphone, OSC, HTTP, prompt-tokenizer, and numerical packages shared by the bridge. The online profiles use the built-in energy VAD unless Silero is already installed. To add Silero CPU VAD to an online environment:

    ```powershell
    python -m pip install -r requirements/vad-silero.txt
    ```

    StreamDiffusion, CuPy, SpoutGL, torchvision, and torchaudio are not imported by this Python OSC bridge and are no longer installed for every transcription backend. Prefer StreamDiffusionTD's own environment instructions. If those visual components intentionally share this Python environment, their former package set is preserved separately in `requirements/streamdiffusion.txt`.

3.  **Environment Setup**:
    Copy the example environment file and keep real credentials in your local `.env` only:

    ```powershell
    Copy-Item .env.example .env
    ```

    The project ignores `.env` and `.env.*` files so API keys are not synced to GitHub. Keep `.env.example` placeholder-only.

    After changing `.env`, validate the effective values before starting the audio or model runtimes:

    ```powershell
    python transcriber.py --check-config
    ```

    The command checks types, supported choices, ports, positive ranges, and related minimum/maximum settings. It prints the effective configuration while replacing configured API keys with `<redacted>`. Invalid settings return exit code `2` with all detected problems in one report.

    `CAPRIOLE_API_KEY` is optional. It is required only when the standalone prompt-refinement chain contains a `capriole:` route. Keep it in `.env` or the process environment; never add a real key to `.env.example`.

    Optional live transcription settings:

    ```env
    # Recommended default: optimized local Whisper translation on a CUDA GPU.
    TRANSCRIPTION_BACKEND=faster_whisper
    WHISPER_MODEL_SIZE=small
    WHISPER_DEVICE=cuda
    # faster-whisper runs on the GPU while int8_float16 reduces its memory footprint.
    FASTER_WHISPER_COMPUTE_TYPE=int8_float16
    FASTER_WHISPER_CPU_THREADS=4
    FASTER_WHISPER_NUM_WORKERS=1
    # Shared local Whisper speed/latency tuning. Use small/base for faster but lower-quality output.
    WHISPER_TRANSCRIPTION_INTERVAL=0.8
    WHISPER_MIN_AUDIO_SECONDS=0.8
    WHISPER_MAX_AUDIO_SECONDS=6.0
    WHISPER_BEAM_SIZE=1
    WHISPER_BEST_OF=1
    WHISPER_TEMPERATURE=0.0
    WHISPER_CONDITION_ON_PREVIOUS_TEXT=false
    WHISPER_LOG_LATENCY=true

    # CPU VAD and stable streaming settings.
    VAD_ENGINE=silero
    VAD_THRESHOLD=0.5
    VAD_ENERGY_THRESHOLD=400
    VAD_PRE_ROLL_SECONDS=0.32
    VAD_SILENCE_SECONDS=0.7
    STREAM_OVERLAP_SECONDS=0.5
    TRANSCRIPT_CONFIRM_UPDATES=2

    # Optional: pin capture to a device reported by --list-audio-devices.
    # Leave unset to follow the Windows system default across reconnects.
    # AUDIO_INPUT_DEVICE_INDEX=2

    # Recover from microphone startup failures and live disconnections.
    AUDIO_RECONNECT_ENABLED=true
    AUDIO_RECONNECT_BASE_SECONDS=0.5
    AUDIO_RECONNECT_MAX_SECONDS=8.0
    AUDIO_MAX_CONSECUTIVE_READ_ERRORS=3
    AUDIO_READ_RETRY_SECONDS=0.1

    # Bounded scheduler: finals have priority and obsolete partials are replaced.
    TRANSCRIPTION_MAX_FINAL_JOBS=8
    # drop_oldest favors live visual freshness; drop_newest preserves queued FIFO history.
    TRANSCRIPTION_FINAL_OVERFLOW_POLICY=drop_oldest
    # Applies to queued jobs and completed results. Set either to 0 to disable that limit.
    TRANSCRIPTION_PARTIAL_MAX_AGE_SECONDS=4.0
    TRANSCRIPTION_FINAL_MAX_AGE_SECONDS=30.0
    TRANSCRIPTION_FINAL_MAX_RETRIES=2
    TRANSCRIPTION_RETRY_BASE_SECONDS=1.0
    TRANSCRIPTION_RETRY_MAX_SECONDS=10.0

    # Initial control profile. Live keyboard and OSC controls still apply.
    DEFAULT_GENDER=neutral
    DEFAULT_AGE=adult
    DEFAULT_VISUAL_MODE=asian_american
    DEFAULT_PROMPT_STYLE=human_focus
    DEFAULT_LANGUAGE=auto

    # OSC output and optional OSC controls/status for TouchDesigner.
    OSC_IP=127.0.0.1
    OSC_PORT=7000
    OSC_CONTROL_ENABLED=true
    OSC_CONTROL_IP=127.0.0.1
    OSC_CONTROL_PORT=7001
    OSC_STATUS_INTERVAL=0.5
    OSC_OUTPUT_ERROR_LOG_INTERVAL=5.0
    # Retry only the latest failed /prompt while the live status loop is running.
    OSC_PROMPT_RETRY_BASE_SECONDS=0.5
    OSC_PROMPT_RETRY_MAX_SECONDS=5.0

    # Human-readable operational console logs and optional rotating JSON Lines files.
    RUNTIME_LOG_LEVEL=info
    RUNTIME_LOG_CONSOLE_ENABLED=true
    # Leave blank to disable persistent logs.
    RUNTIME_LOG_FILE=
    RUNTIME_LOG_MAX_BYTES=5000000
    RUNTIME_LOG_BACKUP_COUNT=3
    # Log overdue workers after this grace period, then keep waiting before cleanup.
    RUNTIME_SHUTDOWN_GRACE_SECONDS=25.0

    # Keep recent scene details while removing repeated overlap between segments.
    SCENE_MEMORY_MAX_WORDS=36
    SCENE_MEMORY_MAX_AGE_SECONDS=20

    # Enforce both SDXL CLIP encoders' prompt limit.
    PROMPT_TOKEN_BUDGET_ENABLED=true
    # Network-free safety fallback when exact tokenizer files are unavailable.
    PROMPT_TOKEN_BUDGET_FALLBACK=conservative
    PROMPT_MAX_TOKENS=77
    PROMPT_MIN_TRANSCRIPT_TOKENS=20
    PROMPT_LOG_TOKENS=true
    PROMPT_TOKENIZER_MODELS=openai/clip-vit-large-patch14,laion/CLIP-ViT-bigG-14-laion2B-39B-b160k

    # Standalone orchestrator.py only. Routes are attempted from left to right.
    PROMPT_REFINEMENT_CHAIN=ollama:gemini-3-flash-preview,ollama:kimi-k2.6:cloud,ollama:gemma4:31b-cloud
    PROMPT_REFINEMENT_OLLAMA_ENDPOINT=http://localhost:11434/api/generate
    PROMPT_REFINEMENT_CAPRIOLE_ENDPOINT=https://api.caprioletech.com/v1/chat
    PROMPT_REFINEMENT_REQUEST_TIMEOUT=15.0
    PROMPT_REFINEMENT_TARGET_TOKENS=70
    PROMPT_REFINEMENT_MAX_OUTPUT_CHARACTERS=1000
    # Required only if a route starts with capriole:.
    # CAPRIOLE_API_KEY="your_capriole_key_here"

    # Recommended online option for StreamDiffusion: multilingual audio -> English prompt text.
    # Uses Groq's hosted Whisper translation endpoint. The free plan has rate limits.
    # Requires internet, a free Groq API key, and sends microphone audio to Groq.
    # TRANSCRIPTION_BACKEND=groq
    # GROQ_API_KEY="your_groq_key_here"
    # Faster Groq settings for lower latency. 3.2s stays below the 20 RPM free limit.
    # Groq translation requires whisper-large-v3; turbo is transcription-only.
    # GROQ_TRANSCRIPTION_MODEL=whisper-large-v3
    # GROQ_TEXT_TRANSLATION_MODEL=llama-3.1-8b-instant
    # GROQ_RESPONSE_FORMAT=text
    # GROQ_ENGLISH_FALLBACK=auto
    # GROQ_TRANSCRIPTION_INTERVAL=3.2
    # GROQ_MIN_AUDIO_SECONDS=1.0
    # GROQ_MAX_AUDIO_SECONDS=6.0
    # GROQ_REQUEST_TIMEOUT=20.0
    # GROQ_LOG_LATENCY=true

    # Experimental hybrid mode:
    # Groq turbo transcribes online, then Argos Translate translates non-English text locally on CPU.
    # This may be faster than Groq audio translation, but quality depends on the local translator.
    # Whisper cannot do this local text translation step; Whisper only translates audio.
    # If Argos cannot translate, groq_text optionally provides an online text-only fallback.
    # TRANSCRIPTION_BACKEND=groq_hybrid
    # GROQ_HYBRID_MODEL=whisper-large-v3-turbo
    # LOCAL_TRANSLATOR=argos
    # LOCAL_TRANSLATOR_TARGET_LANGUAGE=en
    # LOCAL_TRANSLATOR_DEFAULT_SOURCE_LANGUAGE=zh
    # LOCAL_TRANSLATOR_PRELOAD_LANGUAGES=zh,es
    # LOCAL_TRANSLATOR_AUTO_INSTALL=true
    # LOCAL_TRANSLATOR_LOG_LATENCY=true
    # Use groq_text for fallback, or off to keep translation local-only.
    # HYBRID_TRANSLATION_FALLBACK=groq_text

    # Published base limits for both Groq Whisper models:
    # 20 requests/minute, 2,000 requests/day,
    # 7,200 audio seconds/hour, 28,800 audio seconds/day.
    # Your Groq Console Limits page is authoritative for your organization.

    # Recognition-only online experiment. This does not translate to English.
    # TRANSCRIPTION_BACKEND=google
    # GOOGLE_REQUEST_TIMEOUT=20.0
    # GOOGLE_SPEECH_LANGUAGE=en-US
    # GOOGLE_SPEECH_CHINESE_LANGUAGE=zh-CN
    # GOOGLE_SPEECH_SPANISH_LANGUAGE=es-ES
    ```

    Groq documents the same base speech limits for `whisper-large-v3` and `whisper-large-v3-turbo`, but limits apply at the organization level. Check the [Groq rate-limit documentation](https://console.groq.com/docs/rate-limits) and your Console Limits page for the current values assigned to your account.

## Usage

On Windows, use the PowerShell launcher from the project directory.

```powershell
& .\scripts\start_transcriber.ps1 --check-config
& .\scripts\start_transcriber.ps1
```

The launcher uses the existing `venv` or `.venv` (in that order), streams output immediately, and returns the bridge's exit code. It uses the project directory for `.env` and relative paths, including when you call the launcher by absolute path. Pass options such as `--diagnose`, `--list-audio-devices`, or `--replay` to it as you would to `transcriber.py`.

You can also run the interpreter directly from the project directory.

```powershell
& .\venv\Scripts\python.exe -u .\transcriber.py
```

The script path ends in `.py`. A trailing `\` makes Python reject the path. Use your project interpreter for the setup checks below.

1.  **Validate configuration after editing `.env`**:
    ```powershell
    python transcriber.py --check-config
    ```
    Command-line backend, input-device, and startup-control overrides are included in the displayed effective configuration.
2.  **Check the machine once after setup or dependency changes**:
    ```powershell
    python transcriber.py --diagnose
    ```
    Diagnostics start from the same validated configuration, display the exact dependency-profile install command, and report only whether credentials are configured; they never print credential values.
3.  **Open TouchDesigner**: Load your StreamDiffusionTD project and ensure the OSC In DAT is listening on **Port 7000**.
4.  **Choose and test a microphone**: Use the system default or [check the signal](#microphone-level-check) on a specific input before starting transcription:
    ```powershell
    python transcriber.py --list-audio-devices
    python transcriber.py --test-mic --input-device 2
    ```
    Replace `2` with an index from the list. Start the bridge with `python transcriber.py --input-device 2` for one run, or set `AUDIO_INPUT_DEVICE_INDEX=2` in `.env` to keep the selection.
5.  **Start the Pipeline with your `.env` default**:
    ```bash
    python transcriber.py
    ```
    To choose a backend for just one run without editing `.env`:
    ```powershell
    python transcriber.py --backend faster_whisper
    python transcriber.py --backend whisper
    python transcriber.py --backend groq
    python transcriber.py --backend groq_hybrid
    ```
    To override the startup control profile for one run:
    ```powershell
    python transcriber.py --gender woman --age elder --visual-mode black_brown --prompt-style general_scene --language es
    ```
    Accepted values are `man|neutral|woman`, `adult|elder|young`, `asian_american|asian_black_brown|black_brown`, `general_scene|human_focus`, and `auto|en|es|zh`, respectively. Invalid `.env` values are reported together by `--check-config`; invalid command-line values are rejected before startup.

    `faster_whisper` uses CTranslate2 on the CUDA GPU and is the recommended local mode when StreamDiffusion shares the same GPU. `whisper` preserves the original OpenAI Whisper CUDA implementation. Both auto-detect multilingual audio and use Whisper's `translate` task to produce English. `groq` uses online multilingual translation and does not load local Whisper. `groq_hybrid` uses Groq turbo for online transcription, then translates non-English text locally on CPU with Argos Translate when available. If local translation is unavailable or still returns Chinese/Cantonese text, `HYBRID_TRANSLATION_FALLBACK=groq_text` sends only the transcript text through a fast Groq chat model for English cleanup.

    The faster-whisper dependency profile pins CTranslate2 `4.4.0` for this project's current Windows CUDA 12 + cuDNN 8 setup. Silero VAD runs on the CPU. If Silero cannot load, the script reports the problem and automatically uses the energy detector.

    The first `faster_whisper` run downloads and caches its converted Whisper model. Prompt budgeting also caches two small tokenizer configurations. Later launches reuse both local caches. Until both tokenizer caches are ready, conservative offline budgeting keeps prompts bounded and reports `fallback` mode through logs and OSC.

    You can also override the backend for the current PowerShell session:
    ```powershell
    $env:TRANSCRIPTION_BACKEND = "groq"
    python transcriber.py
    ```
6.  **Speak & Control**: The system will automatically capture your speech. Use the keys above or the OSC controls below to change the visuals as you talk.

### Microphone Level Check

If no text appears in TouchDesigner, check the microphone and OSC output separately. `--diagnose` checks that the selected input opens. To see whether that input is picking up sound, run this command and speak for five seconds:

```powershell
& .\scripts\start_transcriber.ps1 --test-mic
```

The check uses the same 16 kHz mono input as the live bridge. It prints the device name, peak level in dBFS, and how many audio blocks exceeded `VAD_ENERGY_THRESHOLD` each second. Watch for the level to rise when you speak. The check does not save or send audio, load a model, or start OSC. Both `--test-mic` and `--list-audio-devices` work without backend credentials.

- **No signal:** All samples were zero. Check mute, then try another input with `--input-device INDEX`.
- **No blocks above threshold:** If you were speaking, move closer or raise the input level. This comparison uses the energy detector, not Silero or speech recognition.
- **Full scale:** The input may be clipping. Lower the microphone gain and try again.

Exit codes are `0` for nonzero input (including level warnings), `1` for silence or capture failure, `2` for invalid settings, and `130` for cancellation with Ctrl+C. Once you see a signal, run [`--test-osc`](#osc-output-to-touchdesigner) to check text delivery to the OSC In DAT.

### Optional LLM Prompt Refinement

LLM refinement is a separate, one-prompt command. It is not part of the microphone loop, so an unavailable model or slow network cannot add latency to `transcriber.py`:

```powershell
python orchestrator.py "a futuristic space station orbiting a dying star"
python orchestrator.py "continue toward the red nebula" --context "wide orbital view"
python orchestrator.py "preview this prompt only" --no-osc
```

`PROMPT_REFINEMENT_CHAIN` is a comma-separated, ordered list of `provider:model` routes. Model names may contain additional colons. The default configuration tries these Ollama identifiers in order:

1. `gemini-3-flash-preview`
2. `kimi-k2.6:cloud`
3. `gemma4:31b-cloud`

These are configured model identifiers, not bundled models. They must already be available through the Ollama endpoint. Replace the chain with models installed or exposed by your Ollama setup. To use Capriole, add a route such as `capriole:your-model-id` and configure `CAPRIOLE_API_KEY`.

Each provider call uses `PROMPT_REFINEMENT_REQUEST_TIMEOUT`. Empty, malformed, non-text, or oversized responses advance to the next route. If all routes fail, the command emits a deterministic prompt based on the input. Operational logs record provider, model, attempt, latency, and output length without recording the supplied prompt or scene context. `PROMPT_REFINEMENT_TARGET_TOKENS` is an instruction to the model; `PROMPT_REFINEMENT_MAX_OUTPUT_CHARACTERS` is the enforced response safety limit.

### Deterministic WAV Replay

Replay an uncompressed 16-bit PCM WAV recording through the live pipeline at real-time speed:

```powershell
python transcriber.py --replay .\sample.wav
python transcriber.py --backend faster_whisper --replay .\sample.wav
```

Replay accepts mono or multichannel PCM input at any valid sample rate. It converts the recording to the runtime's 16 kHz mono format, sends stable chunks through the same VAD and scheduler used by the microphone, drains the final transcription job, and then exits automatically. OSC output and controls remain enabled, so a recording can reproduce a complete TouchDesigner session without PyAudio or a live input device.

Replay and benchmark recordings are validated before the transcription model initializes. Missing files, malformed headers, empty audio, truncated PCM data, and incomplete sample/channel frames produce a readable error and exit code `2`. If a recording is rejected, re-export the complete audio as an uncompressed 16-bit PCM WAV. Valid metadata chunks and their padding are ignored when decoding the audio.

Use diagnostics to check the recording and replay setup before starting the pipeline.

```powershell
python transcriber.py --diagnose --replay .\sample.wav
```

Diagnostics report the sample count and duration after conversion to 16 kHz mono. PyAudio and microphone checks are required only for live capture. The OSC input port is checked when OSC controls are enabled. An invalid recording appears as a failed diagnostic and returns exit code `1`.

`--replay` cannot be combined with `--benchmark` or `--input-device`. Benchmark mode calls the selected local model repeatedly to measure performance; replay mode processes the recording once through the complete streaming system.

### Online Retry Timing

Retryable network and service failures use exponential backoff controlled by `TRANSCRIPTION_RETRY_BASE_SECONDS` and `TRANSCRIPTION_RETRY_MAX_SECONDS` when no usable server hint is available. Final segments may retry up to `TRANSCRIPTION_FINAL_MAX_RETRIES`; partial failures still apply the endpoint cooldown but are not requeued.

Groq's `Retry-After` header accepts finite, non-negative numeric seconds (including zero and fractional seconds) or an HTTP date. A past date means zero delay. Missing, malformed, negative numeric, or non-finite values such as `NaN`, `Infinity`, and `1e309` use the configured fallback backoff instead of disabling future transcription or bypassing the intended delay. Direct hints supplied by backend adapters are validated again before updating the shared cooldown or scheduling a retry.

The fallback maximum does not shorten a valid server-provided delay, and an existing longer endpoint cooldown is preserved. Queue expiry and scene resets still discard obsolete speech without cancelling that endpoint cooldown. The `/retry_in` status and retry logs report the effective remaining cooldown and scheduled retry delay respectively; invalid hints cannot introduce an infinite deadline.

The Google backend sets `GOOGLE_REQUEST_TIMEOUT` (default `20.0` seconds) on SpeechRecognition's [network operation timeout](https://github.com/Uberi/speech_recognition/blob/master/reference/library-reference.rst). The setting must be finite and greater than zero. A socket timeout enters the same capped backoff and final-segment retry flow as other transient request errors. Graceful shutdown waits for in-flight recognition to finish or raise an error. This setting limits blocking network operations; it is not a deadline for the entire recognition call.

### Freshness-First Queue Backpressure

`TRANSCRIPTION_MAX_FINAL_JOBS` bounds finalized speech waiting for transcription. When that queue fills, the default `TRANSCRIPTION_FINAL_OVERFLOW_POLICY=drop_oldest` discards the oldest pending final and admits the newest speech, keeping a live visual performance aligned with the speaker's current intent. Set the policy to `drop_newest` when preserving the already queued FIFO history matters more than freshness.

An older transcription retry never evicts newer queued speech under either policy. Stale jobs, oldest capacity drops, and newest capacity drops are counted separately; `/dropped_jobs` remains the backward-compatible total. Structured scheduler logs identify the dropped segment, incoming segment, source, and active policy.

`TRANSCRIPTION_PARTIAL_MAX_AGE_SECONDS` (default `4.0`) and `TRANSCRIPTION_FINAL_MAX_AGE_SECONDS` (default `30.0`) apply both in the queue and when a completed result is about to update the scene. Age starts at the job's original scheduler submission and includes queue time, transcription, retries, and any wait before applying the result. Results exactly at the limit are accepted; older results are discarded before transcript stabilization, scene-memory changes, or prompt output. Setting either limit to `0` disables that limit for that job type.

These are freshness limits, not request-cancellation timeouts: a model or API call can finish safely, and the pipeline can continue with fresh speech. Increase the limits if your backend routinely takes longer, or set them to `0` when retaining slow results matters more than live freshness, such as during WAV replay. They do not measure time from the start of audio capture.

Expired queued finals also release their per-segment transcript-stabilization state, including retries waiting through a backend cooldown. Cleanup happens whenever expiry is discovered: queue admission, dispatch, retry scheduling, status checks, or replay completion. Expiring a partial alone preserves its segment's state for later updates and the eventual final. If a partial is already running when its final expires or is capacity-dropped, any state it recreates is cleaned up when that attempt ends; the existing result-age limits still decide whether its text can be used. Cleanup does not erase previously accepted scene memory or change drop counters.

The `scheduler_final_expired` log records the expired queued final's segment ID without transcript text. Expiry notifications run synchronously outside the scheduler lock and retain neither discarded audio nor a notification backlog.

`/dropped_expired_results` counts completed results rejected for age. It is a subset of stale drops and is already included once in `/dropped_jobs`; it is not a backend-failure count. The `transcription_result_expired` log includes result age, configured limit, ASR latency, and job identifiers without transcript text. Latency status also updates for discarded results so backend slowdowns remain visible. A scene reset takes precedence over age expiry and keeps its separate intentional-discard behavior.

### Prompt Budgeting Modes

With `PROMPT_TOKEN_BUDGET_ENABLED=true`, the runtime first loads every model in `PROMPT_TOKENIZER_MODELS`. When they are available, `exact` mode measures the prompt against both SDXL CLIP tokenizers. If an import, download, or cache error occurs, the default `PROMPT_TOKEN_BUDGET_FALLBACK=conservative` mode uses a UTF-8 byte upper bound for CLIP's byte-level tokenization, including its two boundary tokens. This fallback can select a minimal prompt variant and retain the newest transcript suffix without network or model files.

The runtime exposes `exact`, `fallback`, `disabled`, or `unavailable` through `/prompt_budget_mode` and structured prompt logs. `/prompt_tokens` is the maximum exact count in `exact` mode and the conservative upper-bound count in `fallback` mode. Set `PROMPT_TOKEN_BUDGET_FALLBACK=off` only when intentionally accepting unbounded prompts after tokenizer failure. `python transcriber.py --diagnose` checks both configured tokenizers with local-only loading and reports whether exact or fallback budgeting would be used.

### Runtime Logging

Operational events use `debug`, `info`, `warning`, `error`, or `critical` levels and identify their subsystem, including `audio`, `backend`, `transcription`, `scheduler`, `prompt`, `osc`, and `control`. Console logs remain human-readable. Set `RUNTIME_LOG_FILE` to enable persistent JSON Lines logs:

```env
RUNTIME_LOG_LEVEL=info
RUNTIME_LOG_CONSOLE_ENABLED=true
RUNTIME_LOG_FILE=logs/voice-to-visual.jsonl
RUNTIME_LOG_MAX_BYTES=5000000
RUNTIME_LOG_BACKUP_COUNT=3
RUNTIME_SHUTDOWN_GRACE_SECONDS=25.0
```

The file rotates before exceeding the configured size and retains the configured number of backups. Each record contains a timestamp, session ID, subsystem, event name, level, message, and relevant metrics. Raw prompt and transcript text remains in the live console instead of the operational file, and configured API keys plus bearer credentials are replaced with `<redacted>`.

OSC send failures produce a rate-limited `osc_output_error` event without including the prompt or transcript value. Audio capture and transcription continue through local socket errors, and the first subsequent successful socket send records `osc_output_recovered`. Set `OSC_OUTPUT_ERROR_LOG_INTERVAL` to control the minimum number of seconds between outage warnings.

### Latest-Prompt Recovery

If sending `/prompt` fails, the output publisher retains one pending prompt. Newer speech or visual-control changes replace that value, so recovery never drains a backlog of obsolete prompts. The live runtime services retries through its existing status loop, even without new speech or when a status snapshot is throttled. Successful status sends do not discard the pending prompt.

`OSC_PROMPT_RETRY_BASE_SECONDS` (default `0.5`) and `OSC_PROMPT_RETRY_MAX_SECONDS` (default `5.0`) control exponential backoff: by default, failed attempts wait `0.5`, `1`, `2`, `4`, then at most `5` seconds between retries. Both values must be finite and positive, and the base must not exceed the maximum. New prompts replace the pending value without resetting the current delay; forced status requests cannot bypass it. A successful prompt send clears the slot and resets the delay. There is no extra retry thread or blocking sleep, and retries continue only while the runtime services status updates.

`/scene_reset` clears pending prompt output before attempting to send the reset, even if that send fails. Closing the publisher also clears pending output: shutdown and WAV replay completion do not wait for network recovery. The one-shot `orchestrator.py` command has no status loop and does not wait to retry a failed send before closing.

Only `/prompt` is retried. Transcript events, control acknowledgements, scene-context text, and other metadata retain their existing best-effort behavior; retries do not duplicate `/transcript_final` events. `osc_prompt_recovered` records that the latest pending prompt was successfully sent, separately from general socket recovery and without prompt text. The existing `prompt_emitted` and `prompt_refreshed` log events include `osc_sent` to distinguish an immediate successful send from a deferred or failed attempt.

OSC uses UDP, so a successful socket send does not confirm receipt. If TouchDesigner restarts or misses a prompt, it can request the current scene once its OSC input is listening again.

### Graceful Shutdown

Ctrl+C and terminal audio failures signal the audio and transcription workers through a shared cancellation event. Retry and idle waits wake immediately, the OSC control server stops accepting changes, and the runtime waits for in-flight work before closing the transcription backend and log session.

`RUNTIME_SHUTDOWN_GRACE_SECONDS` is an observability threshold rather than a destructive timeout. If a worker is still active after the grace period, the runtime records a `worker_shutdown_overdue` warning with the worker name and continues waiting. This preserves cleanup ordering and avoids closing an HTTP session, model, or log handler while a worker is still using it.

The live/replay command returns exit code `0` for normal Ctrl+C or completed replay and `1` for a terminal audio failure or an unexpected worker crash. Argument, configuration, and replay/benchmark WAV validation errors return `2`. Launchers can inspect PowerShell's `$LASTEXITCODE` after the command finishes. A recovered microphone error, a failed transcription segment, or exhausted segment retries leaves the session running and does not mark the whole session as failed.

If the bridge cannot process audio, it stops with exit code `1` and sends `error` on `/audio_status`. Check `/audio_error` in TouchDesigner or the `audio_processing_error` log event to see where it stopped:

- `stream`: The bridge could not process an incoming audio block.
- `finalize`: The bridge could not finish buffered speech at the end of a recording or after an input outage.

For these failures, OSC includes the stage and exception type, such as `Audio processing failed (finalize: RuntimeError)`. The detailed error stays in the structured log. The bridge does not retry a failed segment finalization or report a successful replay. Recoverable microphone read errors and the energy detector fallback still work as usual.

Terminal failure status persists through cleanup, including a worker crash after shutdown was already requested. The `session_stop` log includes `exit_code`, and embedded callers can read `pipeline.exit_code` after `close()` has joined the workers.

If pipeline construction fails or is interrupted, the constructor closes any OSC publisher, transcription backend, and log session it has already created. Caller-supplied components stay open when construction fails. Cleanup errors are logged as `initialization_cleanup_error` when logging is available, and the caller receives the original startup error.

If a worker cannot be created or started, the runtime cancels and joins any workers that already started, stops OSC controls, and closes the output publisher, backend, and owned log session before propagating the original error. The `worker_start_error` log identifies the worker that failed. Shutdown waits for worker startup registration to finish so it cannot close resources underneath a newly started worker. A stopped pipeline cannot be restarted.

If the OSC control thread cannot start, its bound UDP socket is released. An interrupted OSC startup also stops any control thread that already started, allowing the port to be reused. Ctrl+C while the listener or workers are starting follows normal cooperative shutdown.

OSC listener construction, startup, and ownership registration are serialized with shutdown. If an embedded caller closes the pipeline during OSC startup, cleanup waits for registration, stops the listener, and only then closes output, backend, and log resources. Cancellation during that startup step skips audio/transcription worker startup. Starting OSC controls again while a listener is already owned, or after shutdown has been requested, raises an error without opening or replacing a listener; disabled OSC controls remain a no-op.

### Resetting a Scene

Send `/control/reset_scene` with any value to begin a fresh scene. Reset clears rolling scene memory, transcript stabilization, buffered speech and pre-roll, queued final segments, pending retries, and the pending partial snapshot. Audio reads already in progress at reset are discarded when they return; subsequent reads can begin new speech. WAV replay continues from its current position.

An already dispatched transcription may finish, but its result cannot restore old text or schedule another attempt for that speech. Backend rate-limit cooldowns still apply to new speech. Reset is serialized with scene updates and prompt publication, so an older prompt cannot be sent after the `/scene_reset` acknowledgement.

The bridge clears `/partial_text` and `/scene_context`, sends `/prompt_tokens` as `0`, then emits `/scene_reset` as `1` and refreshes runtime status. It does not send an empty `/prompt`; use `/scene_reset` in TouchDesigner to clear any displayed text or visuals immediately, or keep the last visual until new speech produces a prompt.

The `scene_memory_reset` log records the number of discarded queued jobs. Late results and errors produce `transcription_scene_discarded` without transcript text. These intentional reset discards do not increase stale/capacity-drop or failed-job counts.

### OSC Output to TouchDesigner

The startup log's `OSC output to TouchDesigner` line shows where the bridge sends prompts and transcripts. For a dedicated OSC In DAT, turn **Active** on, match the output port (`OSC_PORT`, default `7000`), and set **OSC Address Scope** on its **Connect** page to `/prompt /partial_text`. This keeps periodic status messages from pushing text out of the receiver's history. If you filter the rows downstream, match the complete OSC address. A wildcard such as `*prompt*` can also select token counts and budget status.

To check the text path before starting the microphone, run the OSC test.

```powershell
& .\scripts\start_transcriber.ps1 --test-osc
```

You can also run `python transcriber.py --test-osc` in the project environment. Look for `Voice-to-visual OSC test` at `/partial_text` in the OSC In DAT and in the downstream transcript. The command uses `OSC_IP` and `OSC_PORT`, requires no transcription model or credentials, and leaves the image prompt alone. Exit code `0` confirms the local UDP send. Check the DAT to confirm receipt. Invalid settings return `2`, and a local send failure returns `1`.

| Address | Value |
| :--- | :--- |
| `/prompt` | Complete SDXL prompt |
| `/partial_text` | Current stable transcript |
| `/scene_context` | Rolling merged scene text |
| `/prompt_tokens` | Maximum exact CLIP count, or the conservative upper-bound count in fallback mode |
| `/prompt_budget_mode` | `exact`, `fallback`, `disabled`, or `unavailable` |
| `/transcript_final` | Finalized transcript segment |
| `/backend_status` | `ready`, `transcribing`, `retrying`, `error`, or `stopped` |
| `/backend` | Active transcription backend |
| `/is_speaking` | `1` while VAD detects an active speech segment, otherwise `0` |
| `/queue_depth` | Pending final jobs plus the newest pending partial |
| `/latency_total` | Seconds from scheduler submission until result handling, including queueing, transcription, and waiting to apply the result |
| `/latency_asr` | Seconds spent in the active ASR/translation call |
| `/retry_in` | Seconds until a rate-limited or transiently unavailable backend may be called again |
| `/dropped_jobs` | Total stale or capacity-dropped jobs |
| `/dropped_final_oldest` | Oldest finals or retries discarded at queue capacity |
| `/dropped_final_newest` | Incoming finals rejected at queue capacity |
| `/dropped_expired_results` | Completed results discarded for age; already included in `/dropped_jobs` |
| `/audio_status` | `starting`, `ready`, `degraded`, `reconnecting`, `error`, or `stopped` |
| `/audio_source` | `microphone` or `wav_replay` |
| `/audio_reconnects` | Total microphone reopen attempts during this run |
| `/audio_error` | Latest input error (cleared on recovery), or the processing stage and exception type on terminal processing failure |
| `/audio_device_index` | Resolved PyAudio input-device index, or `-1` for unresolved/default input and WAV replay |
| `/audio_device_name` | Resolved microphone name or replay filename |
| `/gender` | Active gender mode |
| `/age` | Active age mode |
| `/visual_mode` | Active visual identity mode |
| `/prompt_style` | Active human-focus or general-scene mode |
| `/language` | Active language code or `auto` |

Status is captured as one immutable runtime snapshot before serialization. Existing status addresses retain their wire order, and new status counters are appended. Individual UDP send failures are contained at the output boundary, so they do not stop the audio or transcription workers.

### OSC Input from TouchDesigner

Send these messages from TouchDesigner to the bridge's `OSC control server listening` address (`127.0.0.1:7001` by default). Text values accept the names below or the equivalent keyboard key.

`--diagnose` lists the output destination and checks whether the separate control port can bind. It does not test output receipt. If another transcriber or a `.toe` receiver already uses the control port, close that listener or choose a free `OSC_CONTROL_PORT` in `.env` and update the TouchDesigner sender. The bridge can still send text and prompts when the control port is unavailable. Keep the OSC In DAT on `OSC_PORT` and use `--test-osc` to check that path.

| Address | Accepted values |
| :--- | :--- |
| `/control/gender` | `man`, `woman`, `neutral` |
| `/control/age` | `young`, `adult`, `elder` |
| `/control/visual_mode` | `asian_american`, `black_brown`, `asian_black_brown` |
| `/control/prompt_style` | `human_focus`, `general_scene` |
| `/control/language` | `en`, `zh`, `es`, `auto` |
| `/control/reset_scene` | Any value; clears the scene and pending speech, and invalidates older in-flight transcription |
| `/control/request_status` | Any value; immediately emits all runtime status addresses |
| `/control/request_scene` | Any value or no arguments. Resends the latest scene output. |

Accepted profile changes return `/control_ack`; scene resets emit `/scene_reset` after clearing the scene and pending speech. Gender, age, visual-mode, and prompt-style changes immediately resend `/prompt` using the current scene context. `/control/request_status` includes the five active control modes plus `/prompt_budget_mode` so a TouchDesigner interface can resynchronize after either process restarts.

After TouchDesigner starts listening, send `/control/request_scene` to restore the latest `/prompt`, `/partial_text`, `/scene_context`, `/prompt_tokens`, and `/prompt_budget_mode`. The response reuses the last formatted prompt, including any visual control changes, and the last text sent with the scene. It leaves pending speech and scene memory intact. Requests use the same prompt retry rules and never replay `/transcript_final` or `/scene_reset` events.

At startup and after a scene reset, empty `/partial_text` and `/scene_context` values and a zero token count indicate an empty scene. TouchDesigner can use the empty `/scene_context` to clear its display. Only a scene with a prompt includes a `/prompt` message. Send `/control/request_status` separately for runtime and control settings.

## Runtime Structure

- `transcriber.py` coordinates live audio, scheduling, prompt generation, controls, cooperative worker cancellation, and ordered process cleanup. It loads `.env` only when constructing a default pipeline or entering the CLI, so importing the module does not parse, validate, or cache project runtime settings.
- `audio_sources.py` owns lazy PyAudio setup, microphone streams, WAV decoding/resampling, deterministic chunking, replay pacing, and source cleanup.
- `transcription_backends.py` owns lazy model/API setup, backend-specific transcription and translation contracts, audio timing limits, and resource cleanup.
- `dependency_profiles.py` maps each transcription backend to its requirements file and actionable installation command.
- `requirements/` separates shared bridge packages, backend extras, optional Silero VAD, and the external visual-runtime package set.
- `runtime_config.py` loads, types, validates, and safely reports environment-backed configuration.
- `runtime_logging.py` owns session IDs, subsystem context, credential redaction, human console formatting, and rotating JSON Lines files.
- `audio_runtime.py` owns CPU voice activity detectors.
- `runtime_scheduler.py` owns configurable freshness/FIFO overflow handling, bounded final/partial scheduling, retry protection, queued-final expiry notifications, and queue metrics.
- `backend_errors.py` owns retry timing, finite/non-negative delay validation, and `Retry-After` parsing.
- `osc_output.py` owns the immutable runtime-status protocol, thread-safe UDP delivery, latest-prompt retry backoff and invalidation, outage/recovery logging, and in-memory test publisher.
- `osc_control.py` owns the TouchDesigner control server and control aliases.
- `diagnostics.py` owns startup health checks and the standalone microphone level check.
- `transcript_filter.py` conservatively removes known standalone Whisper hallucinations.
- `streaming_core.py` and `prompt_engine.py` own testable speech segmentation, transcript stability, scene memory, and prompt budgeting.

## Local Performance Benchmark

Compare the two local GPU engines with the same 16-bit PCM WAV recording:

```powershell
python transcriber.py --backend faster_whisper --benchmark .\sample.wav --benchmark-runs 3
python transcriber.py --backend whisper --benchmark .\sample.wav --benchmark-runs 3
```

The benchmark shares replay's validated PCM decoder and loads the recording once, before model initialization. It reuses those samples for one warm-up pass and all measured runs, then reports latency and real-time factor for each run. Invalid recordings exit with code `2` without loading a model. A real-time factor below `1.0` means transcription is faster than the recording duration.

Add `--diagnose` to a benchmark command to validate the recording and local backend prerequisites before starting the benchmark. Prompt tokenizer and OSC port checks apply to live and replay sessions.

## Local-First Development

Everyday development, tests, and Git history stay on your computer. GitHub is an optional, occasional backup and collaboration destination, not a requirement for running the project or validating changes. Sync only when requested; batch related changes instead of opening a pull request for every small improvement. The repository's `AGENTS.md` records this default for coding agents.

Install the lightweight test dependencies once for the Python environment you use:

```powershell
python -m pip install -r requirements-test.txt
```

Then run the local check after changes:

```powershell
python scripts/check_project.py
```

The checker compiles project modules, scripts, and tests in memory without importing runtime modules, then runs the unit suite using the same Python interpreter. It does not install packages, download models, call GitHub, or sync Git. Test dependencies must already be installed; missing dependencies produce an installation hint instead of an automatic download. The suite mocks hardware and hosted services; some OSC integration tests use local loopback UDP only. Test output streams live, including progress dots; add `--verbose` to show each test name as it runs. Standard output and error are combined so failure details remain visible on Windows and other platforms. The script also works when called by its absolute path from another working directory.

The test subprocess has a five-minute (`300` second) deadline, including discovery and test execution. A timeout or Ctrl+C stops and reaps the runner, with a short bounded cleanup wait. This does not promise to terminate arbitrary subprocesses independently launched by tests. To allow a longer run, set a finite timeout greater than zero:

```powershell
python scripts/check_project.py --verbose --timeout 600
```

Exit codes are `0` for success, `1` for syntax or test failures (including zero discovered or executed tests), `2` for invalid options, missing prerequisites, or a runner/output failure, `124` for a test timeout, and `130` for Ctrl+C. An empty checkout or missing test files is an error. A file named `test_*.py` alone is not enough: the internal `scripts/run_unit_tests.py` entry point requires actual test cases and checks that the run executes at least one.

For a local Windows compatibility check, install `requirements-test.txt` in each interpreter once, then run:

```powershell
py -3.10 scripts/check_project.py
py -3.11 scripts/check_project.py
```

Local Git commits preserve history without any network access. For a separate backup of committed history, you can create a portable bundle:

```powershell
git bundle create ..\voice-to-visual-backup.bundle --all
git bundle verify ..\voice-to-visual-backup.bundle
```

Copy the bundle to a separate drive or backup location for protection against device loss. A bundle does not include uncommitted changes, untracked files, or ignored files such as `.env`; back up any needed local configuration separately and securely.

### Optional Codex Setup

For development with GPT-6.3 Astra and Extra High reasoning, run the following from a fresh checkout. This preset is for the coding assistant only. It does not change transcription, prompt refinement, or TouchDesigner, and the bridge works without Codex.

```powershell
python scripts/setup_codex.py --show
python scripts/setup_codex.py
```

`--show` prints the two suggested settings without making changes. The second command creates a Git-ignored `.codex/config.toml` in this checkout. If that file already exists, the script leaves it untouched. To adopt the preset manually, update the two top-level keys shown by `--show` in your existing file.

The script does not install Codex, change global settings, or grant project trust. [Codex loads project defaults only for trusted projects](https://learn.chatgpt.com/docs/config-file/config-basic). Use a model and reasoning level available to your account.

### Temporary Test Files and Cleanup

Both validation entry points disable Python bytecode writes before test discovery. The checker also passes that setting to Python subprocesses started by tests, so successful and failed runs avoid leaving new `__pycache__` directories or `.pyc` files. Existing caches and runtime files are preserved. Tests that need scratch files use temporary directories and clean them up after the test.

Coding agents clean up known disposable task artifacts after verification, including one-off validation scripts, redundant review checkouts, scratch files, and completed installation archives. Targets and dependencies must be checked first; a file's age alone does not make it disposable. Prefer the Recycle Bin when practical and report significant cleanup and recoverability. This is part of task completion, not a background cleanup schedule.

Keep required Python environments, tools, active or shared models, source files, reference media, and user outputs. Models downloaded exclusively for an explicitly retired workflow can be removed after checking for shared dependencies. The checker does not install or uninstall packages or delete existing caches, environments, recordings, or models.

### Optional GitHub Checks and Backup

The tracked **Tests** workflow is manual-only: pushes and pull requests do not trigger it. When you choose to run it from GitHub's **Actions** tab, the default is one Ubuntu/Python 3.11 job. Select `full_matrix` for Windows and Ubuntu on Python 3.10 and 3.11. Both modes run the same local checker. Jobs have a ten-minute timeout, and a newer manual run cancels an older Tests run on the same branch. Local Windows tests alone do not verify Linux compatibility.

When a GitHub backup is wanted, review and commit the intended files, then explicitly request a sync. Existing branch protections still apply; a pull request may be needed to update `main`. Avoid routine remote-status polling and API calls between backups.

GitHub's server-side security features are separate from this YAML workflow. This repository has CodeQL default setup configured with a weekly schedule; it and other enabled server-side automation can still run independently. Those security settings and branch protections are intentionally unchanged. Eliminating *all* GitHub automation would require a separate settings decision.

GitHub API quotas are separate from Actions usage. Standard GitHub-hosted Actions runners are currently free for public repositories such as this one; reducing runs mainly reduces activity and resource use, while avoiding repeated API queries reduces quota pressure. See [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions). Package installation, initial model downloads, and online transcription providers have their own network requirements; a local-first development workflow does not remove those.

### Regression Coverage

Scene-reset regression tests cover queued and buffered speech, transcription completing across a reset, late retries and failures, audio capture crossing the reset boundary, and concurrent prompt publication. These tests use simulated backends and recorded OSC output without audio hardware or network requests.

Result-age tests use a simulated clock to cover slow partial and final results, exact-limit acceptance, disabled limits, queue and retry time, discard telemetry, scene-reset precedence, and recovery with fresh speech.

Queue-expiry cleanup tests cover repeated expiry after accepted partials, retry cooldowns, replay completion, preservation of unrelated and active partial state, and partial results or failures arriving after their final was discarded. Scheduler tests verify exactly-once notifications on every purge path, callbacks outside the scheduler lock, and unchanged boundary, disabled-limit, and reset behavior.

OSC prompt-retry tests use a simulated transport and clock to cover recovery without new speech, newest-prompt replacement, visual-control refreshes, capped backoff, forced and throttled status calls, concurrent resets, shutdown cancellation, configuration validation, and non-replay of transcript events. They create no network sockets.

Online retry-timing tests cover invalid and overflowing numeric hints, HTTP dates, adapter-supplied hints, capped fallback delays, preserved server cooldowns, and recovery through the Groq adapter and transcription loop after simulated `429` and `503` responses. Google tests validate timeout configuration, socket-timeout classification, and final-transcript recovery through the transcription loop after a simulated stalled request. Additional cases cover expired queues, scene resets, exhausted final retries, and partial failures without making network requests.

Runtime exit-code tests run the command entry point with real worker threads and simulated audio/backends. They cover audio open/read failures, both worker crash paths, failures during shutdown, normal Ctrl+C, completed replay, recovered microphone outages, and isolated transcription failures while verifying ordered cleanup and the final session log.

Startup regression tests cover cleanup after a partial construction failure, interruption, cleanup errors, and ownership of caller-supplied components. They also cover failure to create or start either worker, direct and command-line startup, interruption before and after a thread starts, concurrent startup/shutdown, and cleanup order. OSC tests verify that a failed control-thread startup releases its loopback port for reuse and that duplicate starts preserve the existing listener.

OSC lifecycle tests use event-controlled startup pauses to cover concurrent shutdown during listener construction and startup, failed or interrupted starts, late and duplicate starts, and bind-failure recovery. A real loopback listener verifies that cancellation skips runtime workers, joins the OSC thread, releases its UDP port, and closes resources exactly once.

WAV validation tests cover truncated headers and PCM payloads, incomplete multichannel frames, empty recordings, unsupported formats, malformed chunk boundaries, valid metadata padding, and resolved diagnostic paths (including Windows path aliases). Command-line tests verify early rejection without model initialization, single-load benchmark samples, unchanged warm-up/timing behavior, and cleanup after benchmark failures.

Local-checker tests cover source selection, non-executing syntax checks, source encodings, missing prerequisites, interpreter and working-directory selection, live UTF-8 output without a trailing newline, verbose output, empty discovery and custom empty suites, discovery errors, timeout validation, hanging discovery and tests, process cleanup after timeouts, interruption and output-reader failures, failure exit codes, and side-effect-free help. Real subprocess checks verify that both validation entry points and their child Python imports leave no new cache files on success or failure while preserving existing caches and runtime files.

The lightweight test requirements omit CUDA, Whisper, PyAudio, and StreamDiffusion because those hardware integrations are mocked in unit tests. The suite also validates the recursive dependency-profile graph and visual-runtime isolation, configuration and startup-profile isolation, command-line precedence, side-effect-free imports, exact and conservative prompt budgeting across Unicode input, WAV conversion and replay, the replay-to-OSC message sequence, OSC failure isolation and status throttling, microphone adapter cleanup and recovery, log rotation, credential redaction, interruptible cancellation, worker crashes, and ordered shutdown. `python transcriber.py --diagnose` remains available even when PyAudio is missing, so a new setup can report the selected profile, prompt-tokenizer readiness, and missing microphone dependency instead of failing during import.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
