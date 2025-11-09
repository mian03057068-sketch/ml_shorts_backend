from fastapi import FastAPI, UploadFile, File, Form
from pytube import YouTube
import whisper
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector
from moviepy.editor import VideoFileClip
import uvicorn
import os
import random

app = FastAPI()

# Ensure folders exist
os.makedirs("uploads", exist_ok=True)
os.makedirs("shorts", exist_ok=True)

@app.post("/generate_shorts")
async def generate_shorts(video: UploadFile = File(None), youtube_url: str = Form(None)):

    # -------------------------------
    # 1. Get video path
    # -------------------------------
    if youtube_url:
        # Download video from YouTube
        yt = YouTube(youtube_url)
        stream = yt.streams.filter(file_extension="mp4", progressive=True).order_by('resolution').desc().first()
        video_path = f"uploads/{yt.title}.mp4"
        stream.download(output_path="uploads", filename=f"{yt.title}.mp4")
    elif video:
        # Use uploaded video
        video_path = f"uploads/{video.filename}"
        with open(video_path, "wb") as f:
            f.write(await video.read())
    else:
        return {"error": "Please provide a video file or YouTube URL"}

    # -------------------------------
    # 2. Whisper Transcription
    # -------------------------------
    model = whisper.load_model("base")
    result = model.transcribe(video_path)
    transcription = result["text"]

    # -------------------------------
    # 3. Scene Detection
    # -------------------------------
    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=27))
    video_manager.set_downscale_factor()
    video_manager.start()
    scene_manager.detect_scenes(frame_source=video_manager)
    scenes = scene_manager.get_scene_list()

    # -------------------------------
    # 4. Create Short Clips
    # -------------------------------
    clip = VideoFileClip(video_path)
    all_shorts = []

    for i, (start, end) in enumerate(scenes):
        short_clip = clip.subclip(start.get_seconds(), end.get_seconds())
        save_path = f"shorts/short_{i}.mp4"
        short_clip.write_videofile(save_path, codec="libx264")
        all_shorts.append(save_path)

    # -------------------------------
    # 5. Select Best 2 Shorts (Random for demo)
    # -------------------------------
    best_two = random.sample(all_shorts, min(2, len(all_shorts)))

    return {
        "transcription": transcription,
        "best_shorts": best_two,
        "all_shorts": all_shorts
    }

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000)
