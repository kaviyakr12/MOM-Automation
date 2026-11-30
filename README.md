# MOM Automation

**An LLM-powered application that converts live audio recordings and uploaded audio/video files into structured Minutes of Meeting (MOM). It automates transcription, information extraction, summarization, and MOM generation, reducing manual effort and saving time spent on post-meeting documentation.**

## Output Screenshots
<p> Home page </p>

<img width="946" height="485" alt="mom 5" src="https://github.com/user-attachments/assets/5ec427a4-2e9d-4280-9281-ed8cf6cc0b71" />

<br>
<br>

<p> Live Recording Transcript </p>

<img width="733" height="240" alt="mom 7" src="https://github.com/user-attachments/assets/468866e5-6f22-4d89-8aef-336ecb08d5b6" />

<br>
<br>

<p> MOM Generated for uploaded file </p>

<img width="935" height="485" alt="mom 1" src="https://github.com/user-attachments/assets/15178690-f31e-46e7-b45e-9d08e855a558" />

<br>
<br>

<img width="939" height="485" alt="mom 2" src="https://github.com/user-attachments/assets/d48bebda-cb72-4f8d-96ba-6653482ee12b" />

<br>
<br>

<img width="942" height="413" alt="mom 4" src="https://github.com/user-attachments/assets/072ada9c-82a5-4bd6-9fc6-facacba81db6" />

## Project Structure 

- **Transcription/**
  - `mom.py` – Main Python application and workflow orchestration
  - `mom.html` – Application interface and JavaScript functionality
  - `README.md` – Project documentation


## Prerequisites

- Windows operating system
- Python 3.9 or later
- FFmpeg
- Ollama
- Mistral model
- Microphone (for live audio recording)

  
## Technologies Used

- Python                   –        Core application logic and workflow orchestration
- HTML, CSS, JavaScript    –        User interface and interactions
- PyWebView                –        Desktop application interface and Python–JavaScript integration
- FFmpeg                   –        Audio extraction from video files
- Faster-Whisper           –        Speech-to-text transcription
- ThreadPoolExecutor       –        Parallel audio chunk processing
- Regex                    –        Transcript cleaning and text processing
- Ollama (Mistral)         –        Local LLM-based MOM generation


## Features

- **Multiple Input Sources:** Supports live audio recording through microphone and system audio, along with uploaded audio/video files.
- **Audio Preprocessing:** Normalizes audio, removes silence, and divides recordings into manageable chunks with overlapping segments.
- **Parallel Processing:** Processes audio chunks concurrently to improve transcription speed.
- **Speech-to-Text:** Converts audio into text using Faster-Whisper with multilingual support.
- **Transcript Cleaning:** Removes filler words, duplicate content, and unnecessary formatting.
- **LLM-Based Summarization:** Uses Ollama with Mistral to generate structured JSON containing agendas, discussions, decisions, and next steps.
- **Privacy-Focused Processing:** Uses a local LLM and in-memory transcript processing to help protect confidential meeting information.






