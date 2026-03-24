import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import streamlit as st
from anthropic import Anthropic
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from moviepy.editor import AudioFileClip, ColorClip, CompositeVideoClip, ImageClip, concatenate_videoclips


# -----------------------------
# Config & Environment
# -----------------------------
load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")  # Rachel default

APP_TITLE = "🏠 Emlak Reels/TikTok Video Üretici (MVP)"


@dataclass
class PropertyData:
    metrekare: str
    oda_sayisi: str
    konum: str
    fiyat: str
    ekstra_ozellikler: str


# -----------------------------
# UI Helpers
# -----------------------------
def render_sidebar() -> None:
    st.sidebar.header("API Durumu")
    st.sidebar.write(
        f"Anthropic API: {'✅ Hazır' if ANTHROPIC_API_KEY else '❌ Eksik (ANTHROPIC_API_KEY)'}"
    )
    st.sidebar.write(
        f"ElevenLabs API: {'✅ Hazır' if ELEVENLABS_API_KEY else '❌ Eksik (ELEVENLABS_API_KEY)'}"
    )
    st.sidebar.write(
        f"ElevenLabs Voice ID: {'✅ Ayarlı' if ELEVENLABS_VOICE_ID else '❌ Eksik (ELEVENLABS_VOICE_ID)'}"
    )


# -----------------------------
# Anthropic (Script Engine)
# -----------------------------
def generate_script_with_anthropic(property_data: PropertyData) -> str:
    if not ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY bulunamadı. Lütfen .env dosyasını kontrol edin.")

    prompt = (
        "Sen profesyonel bir emlak pazarlamacısısın. "
        "Verilen ev bilgilerini kullanarak 30 saniyelik, enerjik, dikkat çekici, "
        "kancası (hook) ve eylem çağrısı (CTA) olan bir Türkçe sosyal medya seslendirme metni yaz. "
        "Sadece okunacak metni ver.\n\n"
        f"Metrekare: {property_data.metrekare}\n"
        f"Oda Sayısı: {property_data.oda_sayisi}\n"
        f"Konum: {property_data.konum}\n"
        f"Fiyat: {property_data.fiyat}\n"
        f"Ekstra Özellikler: {property_data.ekstra_ozellikler}\n"
    )

    try:
        client = Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=400,
            temperature=0.7,
            messages=[{"role": "user", "content": prompt}],
        )

        if not response.content:
            raise RuntimeError("Anthropic boş yanıt döndürdü.")

        text_blocks = [block.text for block in response.content if hasattr(block, "text")]
        script = "\n".join(text_blocks).strip()

        if not script:
            raise RuntimeError("Anthropic yanıtı metin içermiyor.")

        return script
    except Exception as exc:
        raise RuntimeError(f"Senaryo oluşturulurken hata oluştu: {exc}") from exc


# -----------------------------
# ElevenLabs (TTS)
# -----------------------------
def synthesize_speech_with_elevenlabs(script_text: str, output_audio_path: Path) -> Path:
    if not ELEVENLABS_API_KEY:
        raise ValueError("ELEVENLABS_API_KEY bulunamadı. Lütfen .env dosyasını kontrol edin.")

    try:
        client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
        audio_stream = client.text_to_speech.convert(
            voice_id=ELEVENLABS_VOICE_ID,
            output_format="mp3_44100_128",
            text=script_text,
            model_id="eleven_multilingual_v2",
        )

        with open(output_audio_path, "wb") as f:
            for chunk in audio_stream:
                if chunk:
                    f.write(chunk)

        if not output_audio_path.exists() or output_audio_path.stat().st_size == 0:
            raise RuntimeError("ElevenLabs ses dosyası üretmedi.")

        return output_audio_path
    except Exception as exc:
        raise RuntimeError(f"Seslendirme üretilirken hata oluştu: {exc}") from exc


# -----------------------------
# MoviePy (Video Engine)
# -----------------------------
def _build_vertical_image_clip(image_path: Path, duration: float) -> CompositeVideoClip:
    # 9:16 output
    target_w, target_h = 1080, 1920

    # Foreground: fit inside while preserving aspect ratio
    fg = ImageClip(str(image_path)).set_duration(duration)
    fg = fg.resize(height=target_h)
    if fg.w > target_w:
        fg = fg.resize(width=target_w)

    # Black background (letterbox/pillarbox)
    bg = ColorClip(size=(target_w, target_h), color=(0, 0, 0)).set_duration(duration)

    composite = CompositeVideoClip([bg, fg.set_position("center")], size=(target_w, target_h)).set_duration(duration)
    return composite


def create_video_from_images_and_audio(
    image_paths: List[Path],
    audio_path: Path,
    output_video_path: Path,
) -> Path:
    if not image_paths:
        raise ValueError("Video üretmek için en az bir fotoğraf yüklemelisiniz.")

    try:
        audio_clip = AudioFileClip(str(audio_path))
        total_audio_duration = float(audio_clip.duration)
        if total_audio_duration <= 0:
            raise RuntimeError("Ses dosyası süresi geçersiz.")

        per_image_duration = total_audio_duration / len(image_paths)
        if per_image_duration <= 0:
            raise RuntimeError("Fotoğraf başına süre hesaplanamadı.")

        image_clips = [_build_vertical_image_clip(img, per_image_duration) for img in image_paths]
        slideshow = concatenate_videoclips(image_clips, method="compose")

        final_video = slideshow.set_audio(audio_clip).set_duration(total_audio_duration)
        final_video.write_videofile(
            str(output_video_path),
            fps=30,
            codec="libx264",
            audio_codec="aac",
            preset="medium",
            threads=4,
            verbose=False,
            logger=None,
        )

        # cleanup moviepy objects
        final_video.close()
        slideshow.close()
        audio_clip.close()
        for clip in image_clips:
            clip.close()

        if not output_video_path.exists() or output_video_path.stat().st_size == 0:
            raise RuntimeError("Video dosyası üretilemedi.")

        return output_video_path
    except Exception as exc:
        raise RuntimeError(f"Video oluşturulurken hata oluştu: {exc}") from exc


# -----------------------------
# Temp File Helpers
# -----------------------------
def save_uploaded_images(uploaded_files, temp_dir: Path) -> List[Path]:
    image_paths: List[Path] = []
    for idx, file in enumerate(uploaded_files):
        suffix = Path(file.name).suffix.lower() or ".jpg"
        image_path = temp_dir / f"image_{idx}{suffix}"
        with open(image_path, "wb") as f:
            f.write(file.getbuffer())
        image_paths.append(image_path)
    return image_paths


def cleanup_temp_dir(path: Optional[Path]) -> None:
    if not path:
        return
    try:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
    except Exception:
        pass


# -----------------------------
# Streamlit App
# -----------------------------
def main() -> None:
    st.set_page_config(page_title="Emlak Video Üretici", page_icon="🏠", layout="wide")
    st.title(APP_TITLE)
    st.caption("Fotoğraflardan saniyeler içinde AI seslendirmeli 9:16 sosyal medya videosu üretin.")

    render_sidebar()

    with st.form("property_form"):
        st.subheader("İlan Bilgileri")

        col1, col2 = st.columns(2)
        with col1:
            metrekare = st.text_input("Metrekare", placeholder="Örn: 120")
            oda_sayisi = st.text_input("Oda Sayısı", placeholder="Örn: 3+1")
            konum = st.text_input("Konum", placeholder="Örn: İstanbul / Kadıköy")
        with col2:
            fiyat = st.text_input("Fiyat", placeholder="Örn: 8.500.000 TL")
            ekstra_ozellikler = st.text_area(
                "Ekstra Özellikler",
                placeholder="Örn: Deniz manzarası, otopark, ebeveyn banyosu, site içinde...",
            )

        uploaded_files = st.file_uploader(
            "Ev fotoğraflarını yükleyin (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )

        submitted = st.form_submit_button("🎬 Videoyu Üret")

    if not submitted:
        return

    if not uploaded_files:
        st.error("Lütfen en az bir fotoğraf yükleyin.")
        return

    property_data = PropertyData(
        metrekare=metrekare,
        oda_sayisi=oda_sayisi,
        konum=konum,
        fiyat=fiyat,
        ekstra_ozellikler=ekstra_ozellikler,
    )

    temp_dir: Optional[Path] = None

    try:
        progress = st.progress(0)
        status = st.status("İşlem başlatılıyor...", expanded=True)

        temp_dir = Path(tempfile.mkdtemp(prefix="emlak_video_"))
        progress.progress(10)
        status.update(label="Geçici klasör hazırlandı.", state="running")

        image_paths = save_uploaded_images(uploaded_files, temp_dir)
        progress.progress(25)
        status.write(f"{len(image_paths)} fotoğraf kaydedildi.")

        status.update(label="Senaryo oluşturuluyor (Anthropic)...", state="running")
        script_text = generate_script_with_anthropic(property_data)
        progress.progress(45)
        st.subheader("Üretilen Seslendirme Metni")
        st.write(script_text)

        status.update(label="Seslendirme oluşturuluyor (ElevenLabs)...", state="running")
        audio_path = temp_dir / "voiceover.mp3"
        synthesize_speech_with_elevenlabs(script_text, audio_path)
        progress.progress(65)

        status.update(label="Video kurgulanıyor (MoviePy)...", state="running")
        output_video_path = temp_dir / "output.mp4"
        create_video_from_images_and_audio(image_paths, audio_path, output_video_path)
        progress.progress(95)

        status.update(label="Video başarıyla oluşturuldu ✅", state="complete")
        progress.progress(100)

        st.success("Video üretimi tamamlandı!")
        st.video(str(output_video_path))

        with open(output_video_path, "rb") as vf:
            video_bytes = vf.read()

        st.download_button(
            label="📥 Videoyu İndir",
            data=video_bytes,
            file_name="output.mp4",
            mime="video/mp4",
        )

    except Exception as exc:
        st.error(f"Bir hata oluştu: {exc}")
    finally:
        # NOTE: output video bytes already loaded into memory for download.
        cleanup_temp_dir(temp_dir)


if __name__ == "__main__":
    main()
