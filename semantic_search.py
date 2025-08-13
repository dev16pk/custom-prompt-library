from typing import List, Dict, Tuple, Optional
from math import sqrt
from sqlalchemy.orm import Session
from database_unified import Prompt, PromptEmbedding
import logging
import os


def _try_import_sentence_transformers():
    """
    Best-effort optional import for transformer-based embeddings.
    Returns a tuple (SentenceTransformer class or None, model_name string).
    """
    model_name = os.getenv("MODEL_NAME", "all-MiniLM-L6-v2")
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        return SentenceTransformer, model_name
    except Exception:
        return None, model_name

class SemanticSearchEngine:
    def __init__(self):
        """
        Dual-mode semantic search engine.
        - If sentence-transformers is available, uses transformer embeddings
          (default model: env MODEL_NAME or all-MiniLM-L6-v2) and stores them
          into the database.
        - Otherwise falls back to a lightweight bag-of-words cosine similarity
          that works offline with zero heavy dependencies.
        """
        self.logger = logging.getLogger(__name__)
        self._st_cls, self._model_name = _try_import_sentence_transformers()
        self._st_model = None
        self._model_loaded = False
        # Don't load model during initialization - load lazily when first needed
    
    def _ensure_model_loaded(self):
        """Load the transformer model if available and not already loaded."""
        if self._model_loaded or self._st_cls is None:
            return
        
        try:
            self._st_model = self._st_cls(self._model_name)
            self.logger.info(f"Transformer model loaded: {self._model_name}")
            self._model_loaded = True
        except Exception as exc:
            self.logger.warning(f"Failed to load transformer model '{self._model_name}': {exc}")
            self._st_cls = None
            self._st_model = None
            self._model_loaded = True  # Mark as loaded to avoid retrying
        
    def _tokenize(self, text: str) -> Dict[str, int]:
        """Convert text to a frequency dictionary of tokens."""
        try:
            text = (text or "").lower()
            token = []
            for ch in text:
                if ch.isalnum() or ch.isspace():
                    token.append(ch)
                else:
                    token.append(" ")
            tokens = "".join(token).split()
            freq: Dict[str, int] = {}
            for t in tokens:
                if len(t) < 2:
                    continue
                freq[t] = freq.get(t, 0) + 1
            return freq
        except Exception:
            return {}

    def _cosine(self, a: Dict[str, int], b: Dict[str, int]) -> float:
        if not a or not b:
            return 0.0
        dot = 0.0
        for t, av in a.items():
            bv = b.get(t)
            if bv:
                dot += av * bv
        if dot == 0.0:
            return 0.0
        norm_a = sqrt(sum(v * v for v in a.values()))
        norm_b = sqrt(sum(v * v for v in b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(dot / (norm_a * norm_b))
    
    def store_prompt_embedding(self, db: Session, prompt_id: int, text: str) -> bool:
        """
        Persist an embedding for a prompt when transformer mode is available.
        In lightweight mode, this is a no-op and returns True.
        """
        if not text:
            return False
        # Ensure model is loaded
        self._ensure_model_loaded()
        
        # Lightweight mode: skip persistence
        if self._st_model is None:
            return True
        try:
            # Compute embedding and store as JSON list
            vec = self._st_model.encode([text])[0]
            try:
                emb_list = vec.tolist()  # type: ignore[attr-defined]
            except Exception:
                emb_list = [float(x) for x in vec]

            # Upsert behavior
            existing = db.query(PromptEmbedding).filter(PromptEmbedding.prompt_id == prompt_id).first()
            if existing:
                existing.embedding = emb_list
                existing.model_name = self._model_name
            else:
                db.add(PromptEmbedding(prompt_id=prompt_id, embedding=emb_list, model_name=self._model_name))
            db.flush()
            return True
        except Exception as exc:
            self.logger.warning(f"Failed to store embedding for prompt {prompt_id}: {exc}")
            return False
    
    def search_similar_prompts(
        self,
        db: Session,
        query: str,
        limit: int = 10,
        similarity_threshold: float = 0.3,
    ) -> List[Tuple[Prompt, float]]:
        """
        Compute similarity for a query against all prompts.
        - Transformer mode: cosine over persisted or on-the-fly embeddings
        - Lightweight mode: cosine over bag-of-words token counts
        """
        try:
            prompts = db.query(Prompt).all()
            results: List[Tuple[Prompt, float]] = []

            # Transformer mode
            self._ensure_model_loaded()
            if self._st_model is not None:
                try:
                    q_vec = self._st_model.encode([query])[0]
                    try:
                        q_list = q_vec.tolist()  # type: ignore[attr-defined]
                    except Exception:
                        q_list = [float(x) for x in q_vec]
                except Exception as exc:
                    self.logger.warning(f"Failed to encode query with transformer, falling back: {exc}")
                    q_list = None

                if q_list is not None:
                    # Cosine helper for float lists
                    def cosine_list(a: List[float], b: List[float]) -> float:
                        if not a or not b or len(a) != len(b):
                            return 0.0
                        dot = 0.0
                        norm_a = 0.0
                        norm_b = 0.0
                        for av, bv in zip(a, b):
                            dot += av * bv
                            norm_a += av * av
                            norm_b += bv * bv
                        if dot == 0.0 or norm_a == 0.0 or norm_b == 0.0:
                            return 0.0
                        return float(dot / ((norm_a ** 0.5) * (norm_b ** 0.5)))

                    for p in prompts:
                        text = p.processed_text or p.original_text or ""
                        # Use stored embedding if available; otherwise compute on-the-fly (no DB write here)
                        emb_row = None
                        try:
                            emb_row = db.query(PromptEmbedding).filter(PromptEmbedding.prompt_id == p.id).first()
                        except Exception:
                            emb_row = None
                        if emb_row and isinstance(emb_row.embedding, list):
                            pv = [float(x) for x in emb_row.embedding]
                        else:
                            try:
                                _pv = self._st_model.encode([text])[0]
                                try:
                                    pv = _pv.tolist()  # type: ignore[attr-defined]
                                except Exception:
                                    pv = [float(x) for x in _pv]
                            except Exception:
                                pv = []
                        sim = cosine_list(q_list, pv)
                        if sim >= similarity_threshold:
                            results.append((p, sim))

                    results.sort(key=lambda x: x[1], reverse=True)
                    return results[:limit]

            # Lightweight fallback
            qv = self._tokenize(query)
            for p in prompts:
                sim = self._cosine(qv, self._tokenize(p.processed_text or p.original_text or ""))
                if sim >= similarity_threshold:
                    results.append((p, sim))
            results.sort(key=lambda x: x[1], reverse=True)
            return results[:limit]
        except Exception as e:
            logging.error(f"Error in semantic search: {e}")
            return []
    
    def find_similar_prompts_for_clustering(
        self,
        db: Session,
        prompt_id: int,
        similarity_threshold: float = 0.7,
    ) -> List[Tuple[Prompt, float]]:
        """Find similar prompts for clustering using text similarity."""
        try:
            src = db.query(Prompt).filter(Prompt.id == prompt_id).first()
            if not src:
                return []
            sv = self._tokenize(src.processed_text or src.original_text or "")
            others = db.query(Prompt).filter(Prompt.id != prompt_id).all()
            results: List[Tuple[Prompt, float]] = []
            for p in others:
                sim = self._cosine(sv, self._tokenize(p.processed_text or p.original_text or ""))
                if sim >= similarity_threshold:
                    results.append((p, sim))
            results.sort(key=lambda x: x[1], reverse=True)
            return results
        except Exception as e:
            logging.error(f"Error finding similar prompts for clustering: {e}")
            return []
    
    def bulk_generate_embeddings(self, db: Session) -> int:
        """
        Generate embeddings for prompts missing them when transformer mode is available.
        Returns the number of generated embeddings. Lightweight mode returns 0.
        """
        self._ensure_model_loaded()
        if self._st_model is None:
            return 0
        count = 0
        try:
            prompts = db.query(Prompt).all()
            for p in prompts:
                has_emb = False
                try:
                    emb_row = db.query(PromptEmbedding).filter(PromptEmbedding.prompt_id == p.id).first()
                    has_emb = bool(emb_row and emb_row.embedding)
                except Exception:
                    has_emb = False
                if not has_emb:
                    ok = self.store_prompt_embedding(db, p.id, p.processed_text or p.original_text or "")
                    if ok:
                        count += 1
            db.commit()
        except Exception as exc:
            self.logger.warning(f"bulk_generate_embeddings failed: {exc}")
        return count

class PromptRecommendationEngine:
    def __init__(self, semantic_search: SemanticSearchEngine):
        self.semantic_search = semantic_search
    
    def get_recommendations(
        self,
        db: Session,
        query: str,
        user_preferences: Optional[Dict] = None,
        context: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Get prompt recommendations based on query, user preferences, and context.
        Returns enriched recommendations with explanation and confidence scores.
        """
        try:
            # Get semantic similarity results
            semantic_results = self.semantic_search.search_similar_prompts(db, query)
            
            recommendations = []
            for prompt, similarity_score in semantic_results:
                # Calculate additional scores
                popularity_score = min(prompt.usage_count / 100.0, 1.0)  # Normalize usage count
                quality_score = prompt.effectiveness_rating / 5.0 if prompt.effectiveness_rating else 0.5
                recency_score = self._calculate_recency_score(prompt)
                
                # Weight the scores
                final_score = (
                    similarity_score * 0.4 +
                    quality_score * 0.3 +
                    popularity_score * 0.2 +
                    recency_score * 0.1
                )
                
                # Generate explanation
                explanation = self._generate_explanation(prompt, similarity_score, context)
                
                recommendation = {
                    "prompt": {
                        "id": prompt.id,
                        "title": prompt.title,
                        "description": prompt.description,
                        "processed_text": prompt.processed_text,
                        "keywords": prompt.keywords,
                        "tech_stack": prompt.tech_stack,
                        "intent": prompt.intent,
                        "category": prompt.category,
                        "usage_count": prompt.usage_count,
                        "effectiveness_rating": prompt.effectiveness_rating
                    },
                    "scores": {
                        "similarity": similarity_score,
                        "quality": quality_score,
                        "popularity": popularity_score,
                        "recency": recency_score,
                        "final": final_score
                    },
                    "explanation": explanation,
                    "confidence": self._calculate_confidence(final_score, similarity_score)
                }
                
                recommendations.append(recommendation)
            
            # Sort by final score
            recommendations.sort(key=lambda x: x["scores"]["final"], reverse=True)
            return recommendations
            
        except Exception as e:
            logging.error(f"Error generating recommendations: {e}")
            return []
    
    def _calculate_recency_score(self, prompt: Prompt) -> float:
        """Calculate recency score based on last usage and creation date."""
        from datetime import datetime, timedelta
        
        now = datetime.utcnow()
        
        # Use last_used if available, otherwise creation date
        reference_date = prompt.last_used or prompt.created_at
        
        days_old = (now - reference_date).days
        
        # Decay function: newer prompts get higher scores
        if days_old <= 7:
            return 1.0
        elif days_old <= 30:
            return 0.8
        elif days_old <= 90:
            return 0.6
        elif days_old <= 365:
            return 0.4
        else:
            return 0.2
    
    def _generate_explanation(
        self, 
        prompt: Prompt, 
        similarity_score: float, 
        context: Optional[Dict]
    ) -> str:
        """Generate human-readable explanation for why this prompt was recommended."""
        explanations = []
        
        if similarity_score > 0.8:
            explanations.append("High semantic similarity to your query")
        elif similarity_score > 0.6:
            explanations.append("Good semantic match")
        else:
            explanations.append("Moderate semantic relevance")
        
        if prompt.effectiveness_rating and prompt.effectiveness_rating >= 4.0:
            explanations.append("highly rated by users")
        
        if prompt.usage_count > 50:
            explanations.append("frequently used")
        elif prompt.usage_count > 10:
            explanations.append("moderately popular")
        
        if context and context.get("tech_stack"):
            user_tech = set(context["tech_stack"])
            prompt_tech = set(prompt.tech_stack or [])
            if user_tech.intersection(prompt_tech):
                explanations.append("matches your tech stack")
        
        return ", ".join(explanations).capitalize()
    
    def _calculate_confidence(self, final_score: float, similarity_score: float) -> str:
        """Calculate confidence level for the recommendation."""
        if final_score > 0.8 and similarity_score > 0.7:
            return "high"
        elif final_score > 0.6 and similarity_score > 0.5:
            return "medium"
        else:
            return "low"
