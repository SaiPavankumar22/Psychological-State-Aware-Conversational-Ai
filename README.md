<div align="center">

# Sona · Adaptive Voice Studio

A voice assistant that adjusts **what it says and how it sounds** as a conversation unfolds.

[**Get started**](#get-started) · [**Compare voices**](#compare-voices) · [**Technical guide**](documentation.md) · [**Apache 2.0**](LICENSE)

<img src="docs/images/sona-studio.png" width="100%" alt="Sona voice studio with a green voice orb, Start talking control, conversation sidebar and four voice signal meters">

</div>

## A conversation in Sona

Choose a voice, press **Start talking**, then **Stop & send**. Sona shows your transcript first, the reply next, and plays the audio when it arrives. Use **Stop playback** to interrupt it. Press **Space** to start or stop recording, or **Esc** to discard an unsent recording.

<table>
  <tr>
    <td width="77%" valign="top"><img src="docs/images/sona-conversation.png" width="100%" alt="Sample conversation about learning piano, with Aria selected and four estimated signals"></td>
    <td width="23%" valign="top"><img src="docs/images/sona-voices.png" width="100%" alt="Mobile voice menu grouped by Indian and US English, with Neerja selected"></td>
  </tr>
  <tr><td>Desktop · Example reply and estimated signals</td><td>Mobile · Voice picker</td></tr>
</table>

*Screenshots show the actual frontend. The conversation and signal values are simulated, not measurements from a person.*

- **Voice delivery.** Choose among nine voices. Start with Neerja (Indian English) or Aria (US English) for both empathetic and cheerful styles. Other voices still use supported prosody controls.
- **Voice signals.** Mood, energy, clarity and stress are estimates derived from language and audio. Open **Diagnostics** to inspect model scores, trends, delivery settings and whether playback used Azure or the browser.
- **Conversation history.** Search by title, reopen earlier turns, or download all saved conversations for this browser as JSON. The archive includes transcripts, replies, estimated signals and requested voice settings, not audio.

> **For experimentation, not health assessment.** Sona does not diagnose emotions or mental health conditions. A pause, accent, background sound or change in pitch can influence the estimates.

## Get started

Use Python 3.11, a Modal account with GPU access, one supported LLM provider, and Azure Speech for adaptive audio. Qdrant is optional. Run commands from the repository root.

```bash
git clone https://github.com/SaiPavankumar22/Psychological-State-Aware-Conversational-Ai.git
cd Psychological-State-Aware-Conversational-Ai
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install 'modal==1.7.1' fastapi
modal setup
```

### Configure Modal

Copy `.env.example` to `.env`, fill in your values locally, then create the two named secrets. **Do not commit credentials.** If the secrets already exist, review and update them in Modal rather than recreating them.

```bash
modal secret create emotion-env --from-dotenv .env
# Choose ONE configuration for qdrant-credentials:
modal secret create qdrant-credentials MEMORY_DISABLED=1  # No QDRANT_URL: session history only
# OR: put QDRANT_URL and QDRANT_API_KEY in .env.qdrant
# modal secret create qdrant-credentials --from-dotenv .env.qdrant
```

### Run the app

```bash
modal serve backend/main.py    # development URL; leave the command running
# Or publish a persistent deployment:
modal deploy backend/main.py
```

Open the HTTPS URL printed by Modal. Allow microphone access and use the same browser profile and site to return to your conversations. The first image build downloads models. Modal GPU time and provider requests can incur charges.

**Updating an existing deployment?** Pull `main` and redeploy. Older sessions did not record browser ownership or a complete archive, so they are not automatically attached to a browser. See [history and upgrades](documentation.md#history-and-upgrades) before migrating.

## Compare voices

Try four delivery profiles on the same sentence without deploying the GPU backend:

```bash
python -m pip install numpy azure-cognitiveservices-speech
python audition_voice.py --dry-run
```

For WAV files, set `AZURE_TTS_KEY` and `AZURE_TTS_REGION` in your local shell, then run `python audition_voice.py --voice en-IN-NeerjaNeural` or `python audition_voice.py --voice en-US-AriaNeural`. Each run without `--dry-run` requests **four billed syntheses** and saves the files under `auditions/`. The script does not automatically read `.env` or Modal secrets.

## How it works

```mermaid
flowchart LR
    A[Recorded speech] --> B[Whisper and RoBERTa]
    A --> C[Wav2Vec2, AST and acoustics]
    B --> D[Signal fusion and trends]
    C --> D
    D --> E[LLM reply]
    F[Conversation context and optional Qdrant memory] --> E
    D --> G[Voice controller]
    E --> G
    G --> H[Azure Speech]
```

Whisper runs in the Modal container. The reply uses Nebius Gemma 3 27B with OpenAI GPT-4o-mini as fallback. The controller chooses an interaction mode, checks voice capabilities and sets rate, pitch, volume and pauses. See the [technical guide](documentation.md) for data handling, implementation details, testing and limitations.

## Tests

```bash
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
node --check frontend/app.js
```

The offline suite uses simulated Modal storage and in-memory Qdrant. It does not send recordings to a provider. For a real deployment, follow the [live verification checklist](documentation.md#live-verification-checklist).

## Privacy and scope

Modal Dict entries can expire after seven inactive days. Export important conversations regularly. History is scoped to a browser cookie, **not a user account**. Anyone using the same profile can access it. Clearing the cookie removes access, not stored data. Delete conversations before clearing cookies if you want them removed. Exports contain sensitive text. Use a private deployment for personal data; this project does not implement account login or a clinical privacy program.

Licensed under [Apache License 2.0](LICENSE).
