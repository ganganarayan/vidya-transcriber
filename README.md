# vidya-transcriber

Free cloud Whisper worker for the Vidya LMS. It runs on GitHub Actions (public repo: 4 cores, no minute
cap) with faster-whisper large-v3-turbo on the CPU. It uses no external speech API.

Vidya starts it (`workflow_dispatch`) only when a YouTube video has no captions. The run gets just a one-time
job key. It fetches the recording's link from Vidya with the shared secret, transcribes whatever is spoken
(Hindi, English or both, with no translation), and posts the SRT back. Vidya writes the .txt and .srt files into
the LMS repo. The logs show progress only: never the link, never the transcript.

Secret needed in this repo: `TRANSCRIBE_WORKER_SECRET`, the same value as on the Vidya Railway services.
