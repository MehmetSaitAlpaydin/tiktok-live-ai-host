# TikTok Live AI Host

A Windows desktop AI host for TikTok LIVE. A configurable fictional presenter answers chat prompts, talks during quiet stretches, remembers returning gifters, and speaks through an animated avatar.

<img src="profiles/mira/portrait.png" alt="Mira Vale" width="230"> <img src="profiles/deniz/portrait.png" alt="Deniz Arven" width="230">

## Choose a presenter

Mira Vale is the default. She has a dry, easygoing sense of humor. Deniz Arven brings late-night radio energy and short spontaneous stories. Both portraits were generated with the built-in image tool as original, front-facing studio portraits of fictional adults. Mira wears teal and has short wavy hair. Deniz wears burgundy and has curly hair and a close-cropped beard.

To launch with Deniz, set `$env:LIVE_HOST_PROFILE = 'profiles/deniz'` before starting the app from the repository root. For your own presenter, point that variable at a folder containing `persona.txt` and `portrait.png` (JPEG also works). Set `LIVE_HOST_NAME` for the displayed name and `LIVE_HOST_VOICE` for the Edge TTS voice. Persona edits reload automatically. Restart to change profiles or portraits.

## Run on Windows

Use Python 3.10 with Tkinter and install FFmpeg with `ffplay` on your PATH for voice playback.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples\live_llm_chat_gui.py
```

Start Ollama manually. The app defaults to `gemma4:26b`. Pull that model or enter another installed Ollama model in the GUI. Use **Send Test**, then enter your TikTok handle and choose **Connect Live**. Viewers can start a message with `!` to ask a question.

The default voice uses Edge TTS and needs an internet connection. For microphone and speaker-loopback mode, install `requirements-voice-input.txt` and choose both devices under **Input Devices**. Transcription runs locally after the Whisper model download.

For an existing Applio installation, set `AJDAR_APPLIO_DIR` to its root before launch. The two optional RVC model paths are listed in `examples/app_constants.py`. Optional XTTS requires the dependencies in `SLM/tts_standalone/requirements.txt` and a local voice reference at `SLM/ajdar-data.wav` or `SLM/ajdar-data-big.ogg`. For landmark-based animation, install MediaPipe and OpenCV and place a compatible Face Landmarker model at `SLM/face_landmarker.task`.

## Stream behavior

- The avatar shows a viewer's name and prompt when the spoken reply starts. Internal commentary prompts stay off the avatar.
- Commentary continues when chat is quiet and runs on a two-minute cadence during active chat.
- The app uses TikTok gift events for gift history and welcomes. Viewer claims do not count as gifts.
- The app writes preferences and viewer history locally under `SLM/`.

## Verify

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The app uses the [TikTokLive Python client](https://github.com/isaackogan/TikTokLive).
