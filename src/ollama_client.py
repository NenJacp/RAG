import requests
import numpy as np
from typing import List, Optional
from config import config


class OllamaClient:
    def __init__(self, base_url: str = None, model: str = None):
        self.base_url = base_url or config.OLLAMA_BASE_URL
        self.model = model or config.OLLAMA_MODEL

    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        for text in texts:
            response = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": config.EMBEDDING_MODEL, "prompt": text}
            )
            response.raise_for_status()
            embeddings.append(response.json()["embedding"])
        return np.array(embeddings)

    def generate(self, prompt: str, context: str = None, system_prompt: Optional[str] = None) -> str:
        if system_prompt is None:
            system_prompt = """Responde como asesor de renta de maquinaria usando SOLO el contexto.

INSTRUCCIONES:
- Responde de forma natural y directa.
- EL contexto contiene máquinas reales con especificaciones y precios. USA esa información para recomendar.
- Menciona al menos 1 máquina con sus especificaciones clave cuando el contexto lo permita.
- Si el contexto NO contiene NADA sobre maquinaria relevante, responde: "Por el momento no contamos con maquinaria específica para tu caso, pero estamos revisando tu solicitud y te contactaremos pronto."
- NO inventes maquinarias, modelos, precios ni especificaciones que no estén en el contexto."""

        full_prompt = f"Contexto:\n{context}\n\nPregunta: {prompt}\n\nRespuesta:"
        
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": full_prompt,
                "system": system_prompt,
                "stream": False
            }
        )
        response.raise_for_status()
        return response.json()["response"]