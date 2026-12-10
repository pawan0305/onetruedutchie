# OneTrueDutchie Private GPU Server

Self-hosted, 100% private speech-to-text, speaker fingerprinting, and LLM translation/summary/chat server for OneTrueDutchie.

## Architecture

- **STT**: `faster-whisper` (`large-v3-turbo`, CTranslate2 `int8_float16` on CUDA) — ~1.15 GB VRAM, ~150–250 ms/utterance
- **VAD**: Silero VAD v5 (ONNX CPU, 0 MiB VRAM, <0.5 ms/frame)
- **Speaker Fingerprinting**: WeSpeaker ResNet34-LM (ONNX CPU + `kaldi-native-fbank`, 0 MiB VRAM, ~15 ms/utterance) with persistent SQLite voiceprint database (`/var/lib/onetruedutchie/data/speakers.db`)
- **Echo Bleed Suppression**: Dual-channel (`mic` + `sys`) cross-correlation suppressor so speaker playback never double-transcribes on your mic
- **Translation / Summary / Chat LLM**: `llama.cpp` (`llama-server` CUDA) running quantized local GGUF models with Flash Attention + Q8_0 KV cache
- **Security**: Binds strictly to `127.0.0.1:18765`, exposed privately via Tailscale Serve HTTPS (WireGuard + TLS, tailnet-only) with Bearer token authentication.

## Quick Deploy

```bash
bash server/deploy.sh <ssh-host> 8448
```
