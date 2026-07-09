import os
import sys
import logging
from engines.base import BaseProvider

logger = logging.getLogger(__name__)

MODEL_NAME = "tts_models/en/vctk/vits"


class CoquiProvider(BaseProvider):

    def __init__(self, config: dict):
        self._config = config
        self._model = None
        self._gpu = config.get("use_gpu", False)
        logger.info("CoquiProvider configured | model=%s | gpu=%s", MODEL_NAME, self._gpu)

    @property
    def name(self) -> str:
        return "coqui"

    def _load_model(self):
        if self._model is not None:
            return
        # Ensure espeak-ng binary is in PATH (works on both Linux and Windows)
        espeak_dir_candidates = []
        if os.name == "nt":
            espeak_dir_candidates = [
                r"D:\DEPI\Silentia Final\NHA-4-234\TTS component\espeak-ng-old\eSpeak NG",
                r"C:\Program Files\eSpeak NG",
            ]
        for d in espeak_dir_candidates:
            exe = os.path.join(d, "espeak-ng.exe" if os.name == "nt" else "espeak-ng")
            if os.path.isfile(exe) and d not in os.environ.get("PATH", ""):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
                break
        # Ensure espeak-ng data directory is set
        if not os.environ.get("ESPEAK_DATA_DIR"):
            data_candidates = [r"D:\usr\share\espeak-ng-data"]
            if os.name == "nt":
                for d in espeak_dir_candidates:
                    dd = os.path.join(d, "espeak-ng-data")
                    if os.path.isdir(dd):
                        data_candidates.insert(0, dd)
            for c in data_candidates:
                if os.path.isdir(c):
                    os.environ["ESPEAK_DATA_DIR"] = c
                    break
        try:
            from TTS.api import TTS
            logger.info("Loading Coqui TTS model: %s", MODEL_NAME)
            self._model = TTS(MODEL_NAME, gpu=self._gpu)
            logger.info("Coqui TTS model loaded successfully")
        except ImportError:
            raise RuntimeError("Coqui TTS not installed. Run: pip install TTS")
        except Exception as e:
            raise RuntimeError(f"Failed to load Coqui model '{MODEL_NAME}': {e}")

    def synthesize(
        self,
        text: str,
        voice_id: str,
        speed: float,
        output_path: str,
    ) -> str:
        self._load_model()

        if speed != 1.0:
            logger.warning(
                "Coqui VITS does not natively support speed adjustment. "
                "Requested speed=%.1f will be ignored.", speed
            )

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        self._model.tts_to_file(
            text=text,
            speaker=voice_id,
            file_path=output_path,
        )

        if not os.path.exists(output_path):
            raise RuntimeError(f"Coqui TTS wrote no output file at {output_path}")

        return os.path.abspath(output_path)

    def is_available(self) -> bool:
        try:
            import TTS
        except ImportError:
            return False
        import os
        cache = self._config.get("model_cache_dir")
        if cache:
            model_path = os.path.join(cache, "tts_models--en--vctk--vits")
        else:
            # Linux: ~/.local/share/tts/...  Windows: %LOCALAPPDATA%/tts/...
            model_path = os.path.join(
                os.path.expanduser("~"), ".local", "share", "tts",
                "tts_models--en--vctk--vits",
            )
            if not os.path.isdir(model_path):
                local_app_data = os.environ.get("LOCALAPPDATA", "")
                if local_app_data:
                    model_path = os.path.join(
                        local_app_data, "tts",
                        "tts_models--en--vctk--vits",
                    )
        return os.path.isdir(model_path)

    def list_voices(self) -> dict:
        return {
            "male": [
                "p226", "p227", "p232", "p243", "p254",
                "p256", "p258", "p259", "p270", "p271",
                "p274", "p275", "p278", "p279", "p281",
            ],
            "female": [
                "p225", "p228", "p229", "p230", "p231",
                "p233", "p234", "p236", "p237", "p238",
                "p239", "p240", "p241", "p243", "p244",
            ],
        }
