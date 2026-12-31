# Sona · Technical guide

[Studio overview](README.md) · [Deployment](#deployment) · [Turn pipeline](#turn-pipeline) · [Voice controller](#voice-controller) · [History](#history-and-upgrades) · [API](#api-reference) · [Verification](#live-verification-checklist)

Sona is an English, turn-based voice assistant. It estimates conversational cues from a completed recording and adapts the reply and its delivery. It does **not** monitor the microphone continuously, diagnose a condition or measure a person's psychological state directly.

![Sona displaying an example conversation, a voice selector and four signal meters](docs/images/sona-conversation.png)

*Browser capture with a simulated conversation and example signal values. It is not an accuracy or speech-quality benchmark.*

## Deployment

Run from the repository root so Modal can find the files mounted by `backend/main.py`. The local client imports FastAPI and Modal. GPU libraries and models are installed in the remote image, not by the offline test requirements.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install 'modal==1.7.1' fastapi
modal setup
cp .env.example .env
```

Edit `.env` locally. This is an input to `modal secret create --from-dotenv`, not a file the app silently loads. Use the Modal dashboard for existing secrets. Never commit populated files or put credentials in screenshots, issues or logs.

| Modal secret | Variable | Use |
|---|---|---|
| `emotion-env` | `NEBIUS_API_KEY` | Primary LLM: `google/gemma-3-27b-it` via Nebius Token Factory |
| `emotion-env` | `OPENAI_API_KEY` | Fallback LLM: `gpt-4o-mini`. Configure at least one LLM provider. |
| `emotion-env` | `AZURE_TTS_KEY`, `AZURE_TTS_REGION` | Speech resource key and matching region. Default region: `centralindia`. |
| `emotion-env` | `WHISPER_MODEL` | Defaults to `small`. Changing this can require another model download. |
| `qdrant-credentials` | `QDRANT_URL`, `QDRANT_API_KEY` | Enable vector memory. The client currently requires a nonempty key. |
| `qdrant-credentials` | `QDRANT_PORT` | Optional for self-hosted HTTP endpoints. Prefer HTTPS. |

```bash
modal secret create emotion-env --from-dotenv .env
# Choose one of these two configurations, not both:
modal secret create qdrant-credentials MEMORY_DISABLED=1
# modal secret create qdrant-credentials --from-dotenv .env.qdrant

modal serve backend/main.py
# After testing, publish an updated deployment:
modal deploy backend/main.py
```

Both secret **names** must exist. The absence of `QDRANT_URL` disables vector memory; `MEMORY_DISABLED=1` is a placeholder for the required secret, not an override for a configured URL. Without Qdrant, the browser can still reopen, export and delete conversations. A missing Azure configuration leaves text available and the browser may speak it without adaptive SSML.

The Modal class requests an A10G, Python 3.11, a 3,600-second timeout and a 600-second scaledown window. The image installs FFmpeg and preloads Whisper small, RoBERTa, AST, Wav2Vec2 and MiniLM. Build time, latency, cost and regional voice availability vary. A GitHub push alone does not deploy the new image.

## Using the studio

| Action | Behavior |
|---|---|
| Voice selector | Nine voices grouped by locale. Arrow keys, Home and End move focus; Enter or Space selects. Escape or clicking outside dismisses the menu. |
| Start talking | Requests microphone permission. Recording begins only after permission is granted. |
| Stop & send | Stops the microphone, creates a session if needed and submits one recording. Space toggles recording outside other interactive controls. |
| Cancel / Escape | Discards an active recording without opening its WebSocket. It cannot retract a recording already sent. |
| Stop playback | Interrupts the current WAV or browser speech; the completed reply remains in history. |
| New conversation | Creates a separate session, with independent dialogue, trends, retrieval policy and speech settings. |
| Recent | Search titles, select a session to restore it or delete it after confirmation. **Earlier turns** expands the archive above the newest exchange. |
| Export conversations | Download JSON for all conversations accessible to this browser, not just filtered sidebar results. |
| Diagnostics | Inspect recognition, model scores, acoustic features, estimated trends, memory counts, requested delivery and playback source. Some diagnostics only exist during a live turn. |

On small screens, use the panel icon for the sidebar. Transient notifications do not receive pointer events. The orb is a status illustration, not a real-time waveform. The UI honors reduced-motion preferences.

## Turn pipeline

```mermaid
sequenceDiagram
    participant B as Browser
    participant A as FastAPI
    participant M as Modal worker
    participant D as Session storage
    participant L as LLM provider
    participant S as Azure Speech
    B->>A: Recording, session ID, voice name
    A->>D: Check browser ownership
    A-->>B: thinking
    A->>M: Decode and analyze recording
    M->>D: Read existing checkpoint
    M-->>A: Transcript, signals and pending trend state
    A-->>B: transcript
    A->>M: Generate reply and delivery settings
    M->>L: Text, bounded context, estimates and optional memories
    L-->>M: Reply
    M->>D: Save completed turn, controller state and metadata
    M-->>A: Reply and diagnostics
    A-->>B: response_text
    A->>M: Synthesize cleaned reply
    M->>S: SSML
    S-->>M: WAV
    A-->>B: audio_ready
```

1. The browser selects a supported `MediaRecorder` format, preferring WebM/Opus. FFmpeg decodes the submitted clip to 16 kHz mono WAV. Input files are temporary.
2. `process_asr_only` runs speech-to-text plus text classification in parallel with audio analysis. The transcript is sanitized for the reply; repetitive phrases can be collapsed and the text is capped at about 500 characters. The saved transcript is this processed text, not a raw recording.
3. The fusion engine calculates four estimates. The tracker updates its rolling state. Topic changes, explicit recall, session start or a major emotional shift can trigger vector retrieval.
4. `process_llm` resumes the pending tracker and topic state. An unsuccessful LLM call does not by itself append a completed turn. The reply uses temperature 0.7 and a 500-token output cap. The primary provider is tried first; a failure can send the request to the fallback provider.
5. The controller plans delivery. Session state and archive are checkpointed before the response is returned. Optional memory writes can add latency. The client displays the complete text progressively; this is **not token streaming** from the LLM.
6. `synthesize_tts` returns the WAV separately. If synthesis yields no audio, the client attempts browser speech using the complete reply. The fallback does not reproduce Azure's expressive styles.

### Signal extraction

| Source | Implementation | Contribution |
|---|---|---|
| Speech recognition | Local `openai-whisper` inside Modal, English | Transcript. Does not call the hosted Whisper API. |
| Text | `SamLowe/roberta-base-go_emotions` | 28 sigmoid scores, including confusion, joy and sadness |
| Speech emotion | `superb/wav2vec2-large-superb-er` | Softmax scores, mapped using the model's `id2label`: `neu`, `hap`, `ang`, `sad` |
| Audio events | `MIT/ast-finetuned-audioset-10-10-0.4593` | 22 target label patterns matched against AudioSet labels; these are not 22 independently calibrated probabilities |
| Acoustics | Librosa RMS and YIN | Words per second, mean detected pauses over 0.3 s, normalized pitch variability, word count and duration |

`backend/services/fusion.py` maps each model's labels to weighted contributions. The first two rows use model weights. The last two are derived separately, **not** additional direct text/SER/AST blends.

| UI signal | Internal value | Calculation |
|---|---|---|
| Mood | `valence` in −1…1 | 60% text + 20% speech emotion + 20% audio events |
| Energy | `arousal` in 0…1 | 20% text + 60% speech emotion + 20% audio events |
| Clarity | `clarity` in 0…1 | 40% inverse confusion + 30% rate score + 30% fluency |
| Stress | `stress` in 0…1 | 40% activation/valence quadrant + 30% scaled pitch variability + 30% strongest matched distress event |

For clarity, the rate score is `1 − (abs(words_per_second − 4) / 3)^1.5` and fluency is `1 − pause_seconds / 2`, each clipped to 0…1. The stress quadrant averages arousal and `(1 − valence) / 2`. The feature called `jitter` is a normalized pitch coefficient of variation, **not clinical cycle-to-cycle jitter**. Stress uses `clip(5 × jitter, 0, 1)`. These are heuristics; speaker differences, noise, pauses and transcription errors can dominate them. The displayed percentages are not probabilities of a person's mental state.

### Tracking change

`backend/emotional_trends.py` holds eight recent samples per dimension. It calculates a normalized last-step change, an exponential moving average change (α = 0.4) and a weighted regression slope over turn indices. Older observations receive less weight, with a 45-second half-life.

| Available samples | Last step | EMA | Regression |
|---|---:|---:|---:|
| 1 | No trend | — | — |
| 2–3 | 70% | 30% | 0% |
| 4–5 | 40% | 40% | 20% |
| 6–8 | 20% | 40% | 40% |

The confidence heuristic combines sample count and low variance. Instant mode uses the newest values. Trend mode uses time-weighted means. Switching uses thresholds of 0.60 and 0.30 and a 1.5-second dwell time. The trend directions travel with the adaptive state even when the base values are instantaneous. The confidence number describes tracker stability, not model accuracy.

## Voice controller

`backend/services/tts_azure.py` handles the active WebSocket delivery path. It distinguishes **tracker mode** (`instant` or `trend`) from **interaction mode** (how to respond). The controller considers the estimated state, direction of change, previous gate states and reply wording. It does not simply imitate the user's tone.

| Interaction mode | Intended delivery | Base rate | Base pitch |
|---|---|---:|---:|
| De-escalation | Slower and softer | −20% | −8% |
| Support | Warm and measured | −12% | −5% |
| Clarification | Deliberate and clear | −8% | 0% |
| Celebration | Brighter and faster | +10% | +8% |
| Engaged | Conversational emphasis | +5% | +4% |
| Neutral | Balanced | 0% | 0% |

These are starting points, not guaranteed output. Rate, pitch and style degree are smoothed with α = 0.75. Targets are clipped to −40…+35% rate, −25…+25% pitch and 0.3…2.0 degree. Gate transition times persist across restored turns. One delivery profile applies to the entire reply, with sentence pauses and additional pauses for support or de-escalation.

| Voice | Styles requested by this app |
|---|---|
| Neerja · `en-IN-NeerjaNeural` (default) | Empathetic, cheerful, newscast |
| Aria · `en-US-AriaNeural` | Empathetic, cheerful, friendly, newscast-casual |
| Andrew · US multilingual | Empathetic |
| Kavya, Ananya, Aashi, Ava, Emma, Brian | Prosody and pauses without an expressive-style wrapper |

The controller omits `mstts:express-as` for unsupported styles. Check [Microsoft's current voice catalog](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support#text-to-speech-voices) and listen to samples before interpreting an SSML setting as an audible improvement.

## History and upgrades

**Three kinds of memory serve different purposes:**

1. **Model context** — the latest eight dialogue turns. The LLM gets compact summaries of up to 30 characters per utterance plus structured topic and intent data. The full archive is not inserted into the prompt.
2. **Conversation archive** — `conversation-sessions` stores completed turns alongside the serialized controller, tracker, topic detector, retrieval policy and bounded context. `session-metadata` stores browser ownership, title, timestamps and turn count. Listing uses `items.aio()` as an async iterator. Writes use `put.aio()`, reads use `get.aio()` and deletion uses `pop.aio()`.
3. **Optional Qdrant memory** — MiniLM-L6-v2 produces 384-dimensional cosine vectors. Both `episodic_memory` and `semantic_memory` filter by session ID in `user_id`. Memories are scoped to a conversation, not shared across new conversations. At most three of each kind are retrieved. The prompt budget is estimated at four characters per token, not a tokenizer-enforced limit.

Episodic importance combines 30% emotional intensity, 30% topic shift, 20% self-reference and 20% message novelty. Scores above 0.45 qualify. Similar items at or above 0.85 cosine similarity can be reinforced. Semantic extraction is scheduled every fifth turn with a worker-local 60-second cooldown. Explicit recall bypasses the normal 15-second retrieval interval. Qdrant is not the source of the chat archive.

### Browser identity and retention

- The root page issues a random `sona_browser` cookie for up to one year, HTTP-only, SameSite Strict and Secure on HTTPS. Session metadata contains a digest rather than the cookie value. The browser stores its selected session ID under `sonaSession`; the server supplies titles and turns. This is browser isolation, **not account authentication**.
- Reopening a conversation restores earlier messages, the last voice selection, the last estimated signals and a trend chart from recent saved values. It does not replay audio or reconstruct every live model diagnostic.
- The cookie lifetime is **not** a retention guarantee. [Modal Dict](https://modal.com/docs/reference/modal.Dict) entries can expire after seven days of inactivity. Metadata and checkpoints are separate entries. Export important sessions regularly. Qdrant retention is independent.
- **Upgrading from the previous release:** legacy records did not include verified browser ownership. They are not automatically listed or claimed by a new browser. The old rolling buffer cannot reconstruct discarded turns. Back up old data under the operator's control before deploying. Previous sites may also have old `chatSessions` or `currentSessionId` values in local storage; the new UI does not use these for ownership.
- Deletion asks configured Qdrant to remove both kinds of memory before removing the session checkpoint and metadata. On failure the UI retains the entry for retry. This is not a transaction across stores; a retry may finish a partially completed deletion. Keep the original Qdrant configuration connected when deleting its data. Clearing cookies, deleting a chat or switching clusters does not erase existing downloads or provider logs.
- Use one active writer per conversation. Locks are worker-local, not a distributed transaction. History grows with the number of turns and is read as part of the checkpoint. Session listing scans metadata; export assembles the complete JSON in memory. For large or multi-user deployments, use authenticated accounts and a transactional, paginated history store with an explicit retention policy.

## API reference

All paths are relative to the app origin. Open `/` first to establish the browser cookie. Session responses set `Cache-Control: no-store`.

| Method | Path | Result |
|---|---|---|
| GET | `/api/sessions` | `{ "sessions": [...] }`, most recently updated first, scoped to the browser |
| POST | `/api/sessions/new` | New metadata with a server-generated `session_id` |
| GET | `/api/sessions/{session_id}` | Metadata and ordered `turns` |
| GET | `/api/sessions/export` | `exported_at` plus all accessible sessions with their turns |
| DELETE | `/api/sessions/{session_id}` | `{ "success": true }` only after confirmed deletion |
| GET | `/health`, `/liveness` | Basic process status; not a check of provider credentials |
| GET | `/readiness` | Readiness and vector memory availability; unavailable memory can be intentional |

Missing browser identity returns 403. Unknown or unowned sessions return 404. A mismatch between turn count and stored history returns 503 rather than silently exporting an incomplete archive. Failed deletion returns 503; retry after restoring the affected service.

### Archive fields

Each session includes `session_id`, `title`, `created_at`, `last_updated`, `turn_count` and `turns`. Each completed turn includes:

- `timestamp` (Unix seconds), `turn_count`, `user_utterance`, `system_response`, `user_intent`, `topic`;
- `psychological_state` (instant estimates), `adaptive_state` (including trends, mode and confidence);
- `voice_name` and `tts_params` (requested style, degree, rate, pitch, volume, interaction mode and utterance context).

The JSON is plain text. It contains neither audio nor the browser cookie, raw embeddings, extracted Qdrant facts or a guarantee that the requested speech played successfully.

### WebSocket

One recording per connection at `/ws/conversation`. Send a JSON text frame with an existing session ID, a base64 recording without a data-URL prefix and an optional voice name:

```json
{
  "session_id": "session_<ID returned by POST>",
  "audio": "<base64 recording>",
  "voice_name": "en-IN-NeerjaNeural"
}
```

| `status` | Main fields |
|---|---|
| `thinking` | Processing started |
| `transcript` | `transcript`, `model_outputs`, `adaptive_state`, `turn_count` |
| `response_text` | `llm_reply`, `tts_params`, `instant_state`, `adaptive_state`, `memory_view`, `turn_count` |
| `audio_ready` | `tts_audio`: base64 WAV, or an empty string for browser fallback |

The server closes after the turn. Invalid input, ownership failure or rate limiting can close with 1008. Processing failures can close with 1011. The two-second per-session rate gate is worker-local. Check history before manually repeating a submission after an interrupted connection.

## Live verification checklist

Run the offline checks from the repository root first:

```bash
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
node --check frontend/app.js
python audition_voice.py --dry-run
```

`tests/test_voice.py` checks controller behavior and SSML. `tests/test_sessions.py` exercises the FastAPI routes, WebSocket sequence, ten-turn archive, separate browser histories and deletion with an in-memory Qdrant client. Offline tests use stand-ins for Modal storage, recognition and remote services.

Before relying on a deployment:

1. Run `modal serve backend/main.py`. Verify `/health`, `/readiness` and the homepage. Test with a short, non-sensitive sentence. Check the four WebSocket messages and verify the turn number increments once.
2. Compare Neerja and Aria. Open Diagnostics and check for **Azure**, not browser fallback. To isolate synthesis, supply local `AZURE_TTS_KEY` and `AZURE_TTS_REGION`, then run `python audition_voice.py --voice en-IN-NeerjaNeural`. Each non-dry run requests four billed WAV clips under `auditions/`. Listen for warmth, intelligibility and excessive rate or pitch changes.
3. Complete more than eight turns, refresh, switch conversations and reopen the first one. Compare the earliest and latest text to the JSON export. Verify the selected voice, turn count and estimates. Use a separate browser profile to check isolation.
4. When using Qdrant, verify a suitable test memory is written and recalled. Delete only that test conversation; verify its entries disappear from both collections and another test session remains. Check the error state with unavailable memory on a disposable test deployment.
5. On mobile, open the voice menu in portrait and landscape. Cancel a recording and immediately open Diagnostics while the toast is visible. Verify no recording is submitted.

### Troubleshooting

| Symptom | Check |
|---|---|
| Empty history after upgrade | Same host, same browser profile, cookie present, new-format conversations, Modal retention. Do not associate old records just by title. |
| Microphone unavailable | HTTPS, browser permission, OS input device and `MediaRecorder` support. |
| Voice sounds unchanged | Check actual playback source, the selected voice's style support and requested settings in Diagnostics. Browser fallback uses its own voice. |
| Vector memory unavailable | Check both Modal secret names, Qdrant URL/key, connectivity and collection permissions. No URL means intentionally disabled. |
| Deletion not confirmed | Restore access to configured Qdrant and Modal storage, then retry. Do not treat removing local browser data as deletion. |
| Old UI after a GitHub update | Deploy the new revision to the intended Modal environment and reload the printed URL. |

## Code map

| Location | Responsibility |
|---|---|
| `frontend/index.html`, `frontend/styles.css`, `frontend/app.js` | Studio, picker, recording, playback, archive, diagnostics and export |
| `backend/main.py` | Modal image, worker methods, FastAPI routes, session checkpoints and WebSocket orchestration |
| `backend/services/services.py`, `fusion.py` | Model inference, acoustic features and four signal estimates |
| `backend/emotional_trends.py`, `backend/conversation_state.py` | Time series, rolling context and dialogue state |
| `backend/memory_manager.py`, `memory_orchestrator.py`, `memory_store.py` | Retrieval policy, storage decisions and Qdrant operations |
| `backend/services/llm_client.py`, `tts_azure.py` | Response prompts, fallback providers, delivery planning and SSML |
| `audition_voice.py` | Compare four delivery profiles using a fixed sentence |
