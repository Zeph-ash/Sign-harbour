"""
Text-to-Speech Engine
Local speech output for English plus a built-in Hindi and Tamil phrase map.
"""

import logging
import os
import tempfile
import threading
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

TTS_BACKEND = None
try:
    import pyttsx3
    TTS_BACKEND = "pyttsx3"
except ImportError:
    pyttsx3 = None

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    gTTS = None
    GTTS_AVAILABLE = False

try:
    import pygame
    pygame.mixer.init()
    PYGAME_AVAILABLE = True
except Exception:
    pygame = None
    PYGAME_AVAILABLE = False


class TTSEngine:
    """
    Thread-safe Text-to-Speech engine with serialized playback.

    - English: offline pyttsx3 when available, or gTTS + pygame.
    - Hindi / Tamil: built-in phrase map only (no general machine translation);
      uses gTTS + pygame when available. Unmapped text stays in English and
      sets translation_used=False.
    """

    def __init__(self, init_pyttsx: bool = True):
        self.current_language = "en"
        self.is_speaking = False
        self.pyttsx_engine = None
        self.temp_files = []
        self.last_error: Optional[str] = None
        self.last_status: Dict[str, Any] = {"status": "idle"}

        self._lock = threading.Lock()
        self._playback_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._active_thread: Optional[threading.Thread] = None
        self._generation = 0

        if init_pyttsx and TTS_BACKEND == "pyttsx3" and pyttsx3 is not None:
            try:
                self.pyttsx_engine = pyttsx3.init()
                self.pyttsx_engine.setProperty("rate", 150)
                self.pyttsx_engine.setProperty("volume", 1.0)
            except Exception as exc:
                self.pyttsx_engine = None
                self.last_error = f"pyttsx3 unavailable: {exc}"
                logger.warning("pyttsx3 initialization failed: %s", exc)

        self.lang_codes = {
            "en": "en",
            "English": "en",
            "hi": "hi",
            "Hindi": "hi",
            "ta": "ta",
            "Tamil": "ta",
        }

        self.translations = {
            "hi": {
                "Hello": "नमस्ते",
                "Hi": "नमस्ते",
                "Goodbye": "अलविदा",
                "Thank you": "धन्यवाद",
                "Please": "कृपया",
                "Sorry": "माफ़ कीजिए",
                "Yes": "हाँ",
                "No": "नहीं",
                "Help": "मदद",
                "Help!": "मदद!",
                "Emergency": "आपातकाल",
                "Doctor": "डॉक्टर",
                "Hospital": "अस्पताल",
                "Police": "पुलिस",
                "Water": "पानी",
                "Food": "खाना",
                "I am": "मैं हूँ",
                "How are you?": "आप कैसे हैं?",
                "I am fine": "मैं ठीक हूँ",
                "Stop": "रुको",
                "Come here": "यहाँ आओ",
                "My name is": "मेरा नाम है",
                "I need the washroom": "मुझे शौचालय जाना है",
                "I am in pain": "मुझे दर्द हो रहा है",
                "Good": "अच्छा",
                "Bad": "बुरा",
                "I love you": "मैं तुमसे प्यार करता हूँ",
                "Rock on!": "बहुत बढ़िया",
                "I promise": "मैं वादा करता हूँ",
                "Victory!": "जीत",
                "Call me": "मुझे फोन करो",
                "Wait": "रुको",
                "Three": "तीन",
                "Four": "चार",
                "School": "स्कूल",
                "OK": "ठीक है",
                "Okay": "ठीक है",
            },
            "ta": {
                "Hello": "வணக்கம்",
                "Hi": "வணக்கம்",
                "Goodbye": "பிரியாவிடை",
                "Thank you": "நன்றி",
                "Please": "தயவுசெய்து",
                "Sorry": "மன்னிக்கவும்",
                "Yes": "ஆம்",
                "No": "இல்லை",
                "Help": "உதவி",
                "Help!": "உதவி!",
                "Emergency": "அவசரநிலை",
                "Doctor": "மருத்துவர்",
                "Hospital": "மருத்துவமனை",
                "Police": "காவல்துறை",
                "Water": "தண்ணீர்",
                "Food": "உணவு",
                "I am": "நான்",
                "How are you?": "நீங்கள் எப்படி இருக்கிறீர்கள்?",
                "I am fine": "நான் நலமாக இருக்கிறேன்",
                "Stop": "நிறுத்து",
                "Come here": "இங்கே வா",
                "My name is": "என் பெயர்",
                "I need the washroom": "எனக்கு கழிவறை தேவை",
                "I am in pain": "எனக்கு வலிக்கிறது",
                "Good": "நல்லது",
                "Bad": "கெட்டது",
                "School": "பள்ளி",
                "OK": "சரி",
                "Okay": "சரி",
            },
        }
        self._normalized_maps = {
            lang: {k.strip().rstrip(".!?").lower(): v for k, v in phrases.items()}
            for lang, phrases in self.translations.items()
        }

    def set_language(self, language: str):
        """Set the output language."""
        with self._lock:
            self.current_language = self.lang_codes.get(language, "en")

    def get_language(self) -> str:
        """Get current language code."""
        with self._lock:
            return self.current_language

    def translate_with_status(self, text: str, target_lang: Optional[str] = None) -> Tuple[str, bool]:
        """
        Look up text in the built-in phrase dictionary.

        Returns (output_text, translation_used). Never returns broken partial
        substring replacements or claims arbitrary English text was translated.
        """
        cleaned = (text or "").strip()
        if not cleaned:
            return "", False

        lang = target_lang or self.get_language()
        if lang == "en":
            return cleaned, True

        phrase_map = self._normalized_maps.get(lang)
        if not phrase_map:
            return cleaned, False

        normalized = cleaned.rstrip(".!?").strip().lower()
        if normalized in phrase_map:
            return phrase_map[normalized], True

        return cleaned, False

    def translate(self, text: str, target_lang: Optional[str] = None) -> str:
        """Translate text using the built-in phrase map when available."""
        translated, _ = self.translate_with_status(text, target_lang)
        return translated

    def _select_backend(self, effective_lang: str) -> Tuple[Optional[str], Optional[str]]:
        if effective_lang in ("hi", "ta"):
            if GTTS_AVAILABLE and PYGAME_AVAILABLE:
                return "gtts", None
            return None, f"Voice synthesis for '{effective_lang}' requires gTTS and pygame audio."

        if self.pyttsx_engine is not None:
            return "pyttsx3", None
        if GTTS_AVAILABLE and PYGAME_AVAILABLE:
            return "gtts", None
        return None, "No local TTS backend (pyttsx3 or gTTS+pygame) is available."

    def speak(
        self,
        text: str,
        language: Optional[str] = None,
        blocking: bool = False,
    ) -> Dict[str, Any]:
        """
        Speak text in the selected language, stopping any active utterance first.

        Returns a structured status dictionary so callers know whether backend
        playback started or failed/was unavailable.
        """
        cleaned = (text or "").strip()
        if not cleaned:
            res = {
                "status": "empty",
                "engine": "none",
                "spoken": "",
                "translated_text": "",
                "translation_used": False,
                "error": "No text provided to speak.",
            }
            self.last_status = res
            return res

        requested_lang = self.lang_codes.get(language, None) or self.get_language()
        translated_text, translation_used = self.translate_with_status(cleaned, requested_lang)
        effective_lang = requested_lang if translation_used else "en"

        backend, err = self._select_backend(effective_lang)
        if backend is None:
            self.last_error = err
            res = {
                "status": "unavailable",
                "engine": "none",
                "spoken": cleaned,
                "translated_text": translated_text,
                "translation_used": translation_used,
                "language": effective_lang,
                "error": err,
            }
            self.last_status = res
            return res

        # Stop any prior active speech cleanly before queuing the next one
        self.stop()

        prepared_path: Optional[str] = None
        if backend == "gtts":
            try:
                prepared_path = self._synthesize_gtts(translated_text, effective_lang)
            except Exception as exc:
                self.last_error = str(exc)
                logger.warning("gTTS synthesis failed: %s", exc)
                # Fall back to pyttsx3 if speaking English and pyttsx3 is available
                if effective_lang == "en" and self.pyttsx_engine is not None:
                    backend = "pyttsx3"
                    self.last_error = None
                else:
                    res = {
                        "status": "error",
                        "engine": "none",
                        "spoken": cleaned,
                        "translated_text": translated_text,
                        "translation_used": translation_used,
                        "language": effective_lang,
                        "error": f"Speech synthesis failed: {exc}",
                    }
                    self.last_status = res
                    return res

        with self._lock:
            self._generation += 1
            gen = self._generation
            self._stop_event.clear()
            self.last_error = None
            res = {
                "status": "started",
                "engine": backend,
                "spoken": cleaned,
                "translated_text": translated_text,
                "translation_used": translation_used,
                "language": effective_lang,
                "error": None,
            }
            self.last_status = res

        if blocking:
            self._run_playback(translated_text, effective_lang, backend, gen, prepared_path)
            return dict(self.last_status)

        thread = threading.Thread(
            target=self._run_playback,
            args=(translated_text, effective_lang, backend, gen, prepared_path),
            daemon=True,
        )
        with self._lock:
            self._active_thread = thread
        thread.start()
        return res

    def _run_playback(
        self,
        text: str,
        lang: str,
        backend: str,
        generation: int,
        prepared_path: Optional[str] = None,
    ):
        with self._playback_lock:
            if self._stop_event.is_set() or generation != self._generation:
                self._remove_temp_file(prepared_path)
                return
            self.is_speaking = True
            try:
                if backend == "pyttsx3" and self.pyttsx_engine is not None:
                    self._speak_pyttsx3(text)
                elif backend == "gtts":
                    self._play_gtts_file(prepared_path, text, lang)
            except Exception as exc:
                self.last_error = str(exc)
                self.last_status = {
                    **self.last_status,
                    "status": "error",
                    "error": str(exc),
                }
                logger.warning("TTS playback failed (%s): %s", backend, exc)
            finally:
                self.is_speaking = False

    def _speak_pyttsx3(self, text: str):
        if self.pyttsx_engine is None:
            raise RuntimeError("pyttsx3 engine is not initialized")
        self.pyttsx_engine.say(text)
        self.pyttsx_engine.runAndWait()

    def _synthesize_gtts(self, text: str, lang: str) -> str:
        if not GTTS_AVAILABLE or gTTS is None:
            raise RuntimeError("gTTS is not installed")
        if not PYGAME_AVAILABLE or pygame is None:
            raise RuntimeError("pygame mixer is not available")

        fd, temp_path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        with self._lock:
            self.temp_files.append(temp_path)
        try:
            tts = gTTS(text=text, lang=lang, slow=False)
            tts.save(temp_path)
            return temp_path
        except Exception:
            self._remove_temp_file(temp_path)
            raise

    def _remove_temp_file(self, temp_path: Optional[str]):
        if not temp_path:
            return
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass
        with self._lock:
            if temp_path in self.temp_files:
                self.temp_files.remove(temp_path)

    def _play_gtts_file(self, temp_path: Optional[str], text: str, lang: str):
        path = temp_path or self._synthesize_gtts(text, lang)
        try:
            if self._stop_event.is_set():
                return
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                if self._stop_event.is_set():
                    pygame.mixer.music.stop()
                    break
                pygame.time.wait(50)
            try:
                pygame.mixer.music.unload()
            except Exception:
                pass
        finally:
            self._remove_temp_file(path)

    def stop(self):
        """Stop any ongoing speech playback and wait briefly for worker exit."""
        with self._lock:
            self._generation += 1
            self._stop_event.set()
            thread = self._active_thread

        if PYGAME_AVAILABLE and pygame is not None:
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass

        if self.pyttsx_engine is not None:
            try:
                self.pyttsx_engine.stop()
            except Exception:
                pass

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)

        with self._lock:
            if self._active_thread is thread:
                self._active_thread = None
            self.is_speaking = False

    def cleanup(self):
        """Stop active playback and remove any temporary audio files."""
        self.stop()
        with self._lock:
            files = list(self.temp_files)
            self.temp_files.clear()
        for temp_file in files:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except OSError:
                pass
