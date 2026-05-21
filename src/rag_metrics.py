import requests
import re
from typing import List, Dict, Optional, Tuple
import numpy as np
import time
from collections import defaultdict

from config import config


def _parse_score(text: str) -> float:
    match = re.search(r'(\d+\.?\d*)', text)
    if match:
        try:
            score = float(match.group(1))
            return max(0.0, min(1.0, score))
        except ValueError:
            pass
    if "no" in text.lower() and "suficiente" in text.lower():
        return 1.0
    return 0.5


class RAGMetrics:
    def __init__(self):
        self.ollama_url = config.OLLAMA_BASE_URL
        self.model = config.OLLAMA_MODEL
        self.latencies = []

    def _call_llm(self, prompt: str, system: str = None) -> str:
        if system is None:
            system = "Responde de forma concisa y precisa."
        
        response = requests.post(
            f"{self.ollama_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "system": system,
                "stream": False
            }
        )
        return response.json()["response"]

    def context_precision(self, question: str, contexts: List[str], answer: str) -> float:
        prompt = f"""Evalúa la precisión del contexto recuperado.
Pregunta: {question}
Respuesta generada: {answer}

Evalúa si los fragmentos de contexto recuperados fueron precisos y útiles para responder la pregunta.
Responde SOLO con un número entre 0 y 1, nada más:"""
        
        result = self._call_llm(prompt, "Responde solo un número del 0 al 1, sin texto adicional.")
        return _parse_score(result)

    def context_recall(self, question: str, contexts: List[str], answer: str, ground_truth: Optional[str] = None) -> float:
        if ground_truth:
            prompt = f"""Evalúa el recall del contexto.
Pregunta: {question}
Respuesta esperada (ground truth): {ground_truth}
Respuesta generada: {answer}

¿Qué proporción de la información necesaria fue recuperada del contexto?
Responde SOLO con un número entre 0 y 1, nada más:"""
        else:
            prompt = f"""Evalúa si el contexto recuperado es suficiente para responder completamente la pregunta.
Pregunta: {question}
Respuesta generada: {answer}

¿La información recuperada es suficiente para responder completamente la pregunta?
Responde SOLO con un número entre 0 y 1, nada más:"""
        
        result = self._call_llm(prompt, "Responde solo un número del 0 al 1, sin texto adicional.")
        return _parse_score(result)

    def faithfulness(self, question: str, contexts: List[str], answer: str) -> float:
        prompt = f"""Evalúa la fidelidad de la respuesta al contexto.
Pregunta: {question}
Respuesta generada: {answer}

¿La respuesta está fundamentada únicamente en el contexto recuperado (sin alucinaciones)?
Responde SOLO con un número entre 0 y 1, nada más:"""
        
        result = self._call_llm(prompt, "Responde solo un número del 0 al 1, sin texto adicional.")
        return _parse_score(result)

    def answer_relevancy(self, question: str, answer: str) -> float:
        prompt = f"""Evalúa la relevancia de la respuesta.
Pregunta: {question}
Respuesta generada: {answer}

¿La respuesta responde directamente y de forma completa a la pregunta?
Responde SOLO con un número entre 0 y 1, nada más:"""
        
        result = self._call_llm(prompt, "Responde solo un número del 0 al 1, sin texto adicional.")
        return _parse_score(result)

    def evaluate(self, question: str, contexts: List[str], answer: str, ground_truth: Optional[str] = None) -> Dict:
        metrics = {}
        
        start_time = time.time()
        
        metrics["context_precision"] = self.context_precision(question, contexts, answer)
        metrics["context_recall"] = self.context_recall(question, contexts, answer, ground_truth)
        metrics["faithfulness"] = self.faithfulness(question, contexts, answer)
        metrics["answer_relevancy"] = self.answer_relevancy(question, answer)
        
        latency_ms = (time.time() - start_time) * 1000
        metrics["evaluation_latency_ms"] = latency_ms
        self.latencies.append(latency_ms)
        
        return metrics

    def get_latency_p95(self) -> float:
        if not self.latencies:
            return 0.0
        return float(np.percentile(self.latencies, 95))

    def get_average_latency(self) -> float:
        if not self.latencies:
            return 0.0
        return float(np.mean(self.latencies))

    def get_recall_estimate(self, question: str, contexts: List[str]) -> Dict:
        fragments = "\n\n---\n\n".join([f"{i+1}. {c}" for i, c in enumerate(contexts)])
        prompt = f"""Eres un evaluador de sistemas RAG. Dada una pregunta y los fragmentos recuperados de la base de conocimiento, estima el RECALL (proporcion de informacion relevante que fue recuperada).

PREGUNTA: "{question}"

FRAGMENTOS RECUPERADOS ({len(contexts)} en total):
{fragments}

INSTRUCCION:
- Si la informacion para responder esta presente en los fragmentos, el recall es ALTO (90-100%).
- Si falta informacion importante, indica que falta y por que.
- Responde SOLO en este formato exacto:

Recall estimado: XX%
Informacion faltante: [descripcion concisa o "Ninguna"]"""

        result = self._call_llm(prompt)
        
        recall_match = re.search(r'Recall estimado:\s*(\d+)%', result)
        recall = int(recall_match.group(1)) / 100 if recall_match else 0.5
        
        return {
            "estimated_recall": recall,
            "analysis": result
        }