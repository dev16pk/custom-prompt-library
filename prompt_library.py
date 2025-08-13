from typing import List, Dict, Optional, Tuple, Any
from sqlalchemy.orm import Session
from database_unified import Prompt, Tag, PromptTag, SearchHistory, PromptThread, create_tables, get_db
from prompt_processor import PromptProcessor
from semantic_search import SemanticSearchEngine, PromptRecommendationEngine
from tagging_system import TaggingSystem
from thread_clustering import PromptThreadClustering
from datetime import datetime
import logging
import json

class PromptLibrary:
    """
    Main class for the Prompt Library system.
    Provides high-level interface for all prompt library operations.
    """
    
    def __init__(self):
        """Initialize the prompt library with all components."""
        self.processor = PromptProcessor()
        self.semantic_search = SemanticSearchEngine()
        self.recommendation_engine = PromptRecommendationEngine(self.semantic_search)
        self.tagging_system = TaggingSystem()
        self.clustering = PromptThreadClustering(self.semantic_search)
        
        # Database tables are initialized in app.py
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def add_prompt(
        self, 
        raw_prompt: str, 
        user_provided_tags: Optional[List[str]] = None,
        user_provided_title: Optional[str] = None,
        user_provided_description: Optional[str] = None,
        effectiveness_rating: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Add a new prompt to the library with full processing and analysis.
        
        Returns:
            Dict with prompt_id, processing_info, and recommendations
        """
        try:
            with next(get_db()) as db:
                # Validate prompt
                is_valid, validation_reason = self.processor.is_prompt_valid(raw_prompt)
                if not is_valid:
                    return {
                        "success": False,
                        "error": f"Invalid prompt: {validation_reason}",
                        "prompt_id": None
                    }
                
                # Process the prompt
                processing_result = self.processor.clean_and_process_prompt(raw_prompt)
                metadata = self.processor.extract_metadata(processing_result['processed_text'])
                
                # Use user-provided values if available
                title = user_provided_title or processing_result['title']
                description = user_provided_description or processing_result['description']
                
                # Create prompt record
                new_prompt = Prompt(
                    original_text=raw_prompt,
                    processed_text=processing_result['processed_text'],
                    title=title,
                    description=description,
                    keywords=metadata['keywords'],
                    tech_stack=metadata['tech_stack'],
                    entities=metadata['entities'],
                    intent=metadata['intent'],
                    category=metadata['category'],
                    process_flow=metadata['process_flow'],
                    difficulty_level=metadata['difficulty_level'],
                    effectiveness_rating=effectiveness_rating or 0.0
                )
                
                db.add(new_prompt)
                db.flush()  # Get the ID
                
                # Generate and store embedding
                embedding_success = self.semantic_search.store_prompt_embedding(
                    db, new_prompt.id, new_prompt.processed_text
                )
                
                if not embedding_success:
                    self.logger.warning(f"Failed to generate embedding for prompt {new_prompt.id}")
                
                # Auto-generate tags
                auto_tags = self.tagging_system.auto_tag_prompt(
                    new_prompt.processed_text, metadata
                )
                
                # Combine auto-generated and user-provided tags
                all_tags = list(set(auto_tags + (user_provided_tags or [])))
                
                # Assign tags
                tagging_success = self.tagging_system.assign_tags_to_prompt(
                    db, new_prompt.id, all_tags
                )
                
                if not tagging_success:
                    self.logger.warning(f"Failed to assign tags to prompt {new_prompt.id}")
                
                # Find suitable thread for this prompt
                thread_id = self.clustering.find_thread_for_new_prompt(db, new_prompt.id)
                
                if thread_id:
                    # Add to existing thread
                    thread = db.query(PromptThread).filter(PromptThread.id == thread_id).first()
                    if thread:
                        new_prompt.threads.append(thread)
                        thread_info = {
                            "existing_thread": True,
                            "thread_id": thread_id,
                            "thread_name": thread.name
                        }
                    else:
                        thread_info = {"existing_thread": False}
                else:
                    thread_info = {"existing_thread": False}
                
                db.commit()
                
                # Get similar prompts for recommendations
                similar_prompts = self.semantic_search.search_similar_prompts(
                    db, new_prompt.processed_text, limit=5, similarity_threshold=0.4
                )
                
                return {
                    "success": True,
                    "prompt_id": new_prompt.id,
                    "processing_info": {
                        "original_length": len(raw_prompt),
                        "processed_length": len(processing_result['processed_text']),
                        "extracted_keywords": metadata['keywords'],
                        "detected_tech_stack": metadata['tech_stack'],
                        "detected_intent": metadata['intent'],
                        "assigned_tags": all_tags,
                        "embedding_generated": embedding_success
                    },
                    "thread_info": thread_info,
                    "similar_prompts": [
                        {
                            "id": prompt.id,
                            "title": prompt.title,
                            "similarity_score": score
                        }
                        for prompt, score in similar_prompts
                    ]
                }
                
        except Exception as e:
            self.logger.error(f"Error adding prompt: {e}")
            return {
                "success": False,
                "error": str(e),
                "prompt_id": None
            }
    
    def search_prompts(
        self,
        query: str,
        search_type: str = "semantic",  # semantic, keyword, tag-based, hybrid
        filters: Optional[Dict] = None,
        limit: int = 20,
        user_context: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Search for prompts using various search strategies.
        
        Args:
            query: Search query
            search_type: Type of search (semantic, keyword, tag-based, hybrid)
            filters: Additional filters (tech_stack, category, difficulty, etc.)
            limit: Maximum number of results
            user_context: User preferences and context
        """
        try:
            with next(get_db()) as db:
                # Log search query
                self._log_search(db, query, search_type)
                
                results = []
                
                if search_type == "semantic":
                    results = self._semantic_search(db, query, limit, filters)
                elif search_type == "keyword":
                    results = self._keyword_search(db, query, limit, filters)
                elif search_type == "tag-based":
                    results = self._tag_based_search(db, query, limit, filters)
                elif search_type == "hybrid":
                    results = self._hybrid_search(db, query, limit, filters, user_context)
                else:
                    # Default to semantic search
                    results = self._semantic_search(db, query, limit, filters)
                
                # Enforce required tags from filters, if any
                required_tags = []
                if filters and isinstance(filters, dict):
                    required_tags = filters.get("required_tags") or []

                if required_tags:
                    filtered_by_required = []
                    for r in results:
                        try:
                            if self.tagging_system.prompt_has_tags(db, r["id"], required_tags, match_all=True):
                                filtered_by_required.append(r)
                        except Exception:
                            continue
                    results = filtered_by_required

                # Get recommendations for the top results
                if results and search_type in ["semantic", "hybrid"]:
                    recommendations = self.recommendation_engine.get_recommendations(
                        db, query, user_context, {"search_results": results}
                    )
                    
                    # Merge search results with recommendations
                    for i, result in enumerate(results[:5]):  # Top 5 results
                        if i < len(recommendations):
                            result.update({
                                "recommendation_scores": recommendations[i]["scores"],
                                "explanation": recommendations[i]["explanation"],
                                "confidence": recommendations[i]["confidence"]
                            })
                
                return {
                    "success": True,
                    "query": query,
                    "search_type": search_type,
                    "total_results": len(results),
                    "results": results,
                    "filters_applied": filters or {},
                    "suggestions": self._get_search_suggestions(db, query)
                }
                
        except Exception as e:
            self.logger.error(f"Error searching prompts: {e}")
            return {
                "success": False,
                "error": str(e),
                "results": []
            }
    
    def get_prompt_details(self, prompt_id: int) -> Dict[str, Any]:
        """Get detailed information about a specific prompt."""
        try:
            with next(get_db()) as db:
                prompt = db.query(Prompt).filter(Prompt.id == prompt_id).first()
                
                if not prompt:
                    return {"success": False, "error": "Prompt not found"}
                
                # Get tags
                prompt_tags = db.query(Tag).join(PromptTag).filter(
                    PromptTag.prompt_id == prompt_id
                ).all()
                
                # Get threads
                threads = [
                    {
                        "id": thread.id,
                        "name": thread.name,
                        "description": thread.description,
                        "category": thread.category
                    }
                    for thread in prompt.threads
                ]
                
                # Get similar prompts
                similar_prompts = self.semantic_search.search_similar_prompts(
                    db, prompt.processed_text, limit=5, similarity_threshold=0.3
                )
                
                # Update usage count and last used
                prompt.usage_count += 1
                prompt.last_used = datetime.utcnow()
                db.commit()
                
                return {
                    "success": True,
                    "prompt": {
                        "id": prompt.id,
                        "title": prompt.title,
                        "description": prompt.description,
                        "original_text": prompt.original_text,
                        "processed_text": prompt.processed_text,
                        "keywords": prompt.keywords,
                        "tech_stack": prompt.tech_stack,
                        "entities": prompt.entities,
                        "intent": prompt.intent,
                        "category": prompt.category,
                        "process_flow": prompt.process_flow,
                        "difficulty_level": prompt.difficulty_level,
                        "usage_count": prompt.usage_count,
                        "effectiveness_rating": prompt.effectiveness_rating,
                        "created_at": prompt.created_at,
                        "last_used": prompt.last_used,
                        "tags": [tag.name for tag in prompt_tags],
                        "threads": threads
                    },
                    "similar_prompts": [
                        {
                            "id": similar_prompt.id,
                            "title": similar_prompt.title,
                            "similarity_score": score
                        }
                        for similar_prompt, score in similar_prompts if similar_prompt.id != prompt_id
                    ]
                }
                
        except Exception as e:
            self.logger.error(f"Error getting prompt details: {e}")
            return {"success": False, "error": str(e)}
    
    def update_prompt_rating(self, prompt_id: int, rating: float) -> Dict[str, Any]:
        """Update the effectiveness rating for a prompt."""
        try:
            with next(get_db()) as db:
                prompt = db.query(Prompt).filter(Prompt.id == prompt_id).first()
                
                if not prompt:
                    return {"success": False, "error": "Prompt not found"}
                
                # Validate rating
                if not 0.0 <= rating <= 5.0:
                    return {"success": False, "error": "Rating must be between 0.0 and 5.0"}
                
                prompt.effectiveness_rating = rating
                db.commit()
                
                return {"success": True, "new_rating": rating}
                
        except Exception as e:
            self.logger.error(f"Error updating prompt rating: {e}")
            return {"success": False, "error": str(e)}
    
    def get_library_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics about the prompt library."""
        try:
            with next(get_db()) as db:
                total_prompts = db.query(Prompt).count()
                total_tags = db.query(Tag).count()
                total_searches = db.query(SearchHistory).count()
                
                # Category distribution
                category_dist = {}
                categories = db.query(Prompt.category).filter(Prompt.category.isnot(None)).all()
                for (category,) in categories:
                    category_dist[category] = category_dist.get(category, 0) + 1
                
                # Tech stack distribution
                tech_dist = {}
                prompts_with_tech = db.query(Prompt).filter(Prompt.tech_stack.isnot(None)).all()
                for prompt in prompts_with_tech:
                    if prompt.tech_stack:
                        for tech in prompt.tech_stack:
                            tech_dist[tech] = tech_dist.get(tech, 0) + 1
                
                # Most popular tags
                popular_tags = self.tagging_system.get_popular_tags(db, limit=10)
                
                # Recent activity
                recent_prompts = db.query(Prompt).order_by(
                    Prompt.created_at.desc()
                ).limit(5).all()
                
                return {
                    "success": True,
                    "statistics": {
                        "total_prompts": total_prompts,
                        "total_tags": total_tags,
                        "total_searches": total_searches,
                        "category_distribution": category_dist,
                        "tech_stack_distribution": dict(sorted(tech_dist.items(), key=lambda x: x[1], reverse=True)[:10]),
                        "popular_tags": popular_tags,
                        "recent_prompts": [
                            {
                                "id": prompt.id,
                                "title": prompt.title,
                                "created_at": prompt.created_at
                            }
                            for prompt in recent_prompts
                        ]
                    }
                }
                
        except Exception as e:
            self.logger.error(f"Error getting library statistics: {e}")
            return {"success": False, "error": str(e)}
    
    def reorganize_threads(self) -> Dict[str, Any]:
        """Reorganize all prompts into threads using clustering."""
        try:
            with next(get_db()) as db:
                # Generate missing embeddings
                embeddings_generated = self.semantic_search.bulk_generate_embeddings(db)
                
                # Perform clustering
                clustering_results = self.clustering.cluster_prompts_into_threads(db)
                
                return {
                    "success": True,
                    "embeddings_generated": embeddings_generated,
                    "clustering_results": clustering_results
                }
                
        except Exception as e:
            self.logger.error(f"Error reorganizing threads: {e}")
            return {"success": False, "error": str(e)}
    
    def _semantic_search(self, db: Session, query: str, limit: int, filters: Optional[Dict]) -> List[Dict]:
        """Perform semantic search."""
        similar_prompts = self.semantic_search.search_similar_prompts(
            db, query, limit, similarity_threshold=0.2
        )
        
        results = []
        for prompt, similarity_score in similar_prompts:
            if self._apply_filters(prompt, filters):
                results.append({
                    "id": prompt.id,
                    "title": prompt.title,
                    "description": prompt.description,
                    "processed_text": prompt.processed_text,
                    "category": prompt.category,
                    "tech_stack": prompt.tech_stack,
                    "entities": prompt.entities,
                    "intent": prompt.intent,
                    "usage_count": prompt.usage_count,
                    "effectiveness_rating": prompt.effectiveness_rating,
                    "similarity_score": similarity_score,
                    "search_type": "semantic"
                })
        
        return results
    
    def _keyword_search(self, db: Session, query: str, limit: int, filters: Optional[Dict]) -> List[Dict]:
        """Perform keyword-based search."""
        # Simple keyword search in processed text
        prompts = db.query(Prompt).filter(
            Prompt.processed_text.contains(query)
        ).limit(limit).all()
        
        results = []
        for prompt in prompts:
            if self._apply_filters(prompt, filters):
                results.append({
                    "id": prompt.id,
                    "title": prompt.title,
                    "description": prompt.description,
                    "processed_text": prompt.processed_text,
                    "category": prompt.category,
                    "tech_stack": prompt.tech_stack,
                    "intent": prompt.intent,
                    "usage_count": prompt.usage_count,
                    "effectiveness_rating": prompt.effectiveness_rating,
                    "search_type": "keyword"
                })
        
        return results
    
    def _tag_based_search(self, db: Session, query: str, limit: int, filters: Optional[Dict]) -> List[Dict]:
        """Perform tag-based search."""
        # Search for prompts with tags matching the query
        tag_names = query.lower().split()
        results = self.tagging_system.search_prompts_by_tags(
            db, tag_names, match_all=False, limit=limit
        )
        
        # Filter results
        filtered_results = []
        for result in results:
            prompt_id = result["prompt"]["id"]
            prompt = db.query(Prompt).filter(Prompt.id == prompt_id).first()
            if prompt and self._apply_filters(prompt, filters):
                result["prompt"]["search_type"] = "tag-based"
                filtered_results.append(result["prompt"])
        
        return filtered_results
    
    def _hybrid_search(
        self, 
        db: Session, 
        query: str, 
        limit: int, 
        filters: Optional[Dict],
        user_context: Optional[Dict]
    ) -> List[Dict]:
        """Perform hybrid search combining multiple strategies."""
        # Get results from different search strategies
        semantic_results = self._semantic_search(db, query, limit//2, filters)
        keyword_results = self._keyword_search(db, query, limit//2, filters)
        tag_results = self._tag_based_search(db, query, limit//2, filters)
        
        # Combine and deduplicate results
        all_results = {}
        
        # Add semantic results with high weight
        for result in semantic_results:
            result["hybrid_score"] = result.get("similarity_score", 0.5) * 0.6
            all_results[result["id"]] = result
        
        # Add keyword results
        for result in keyword_results:
            if result["id"] in all_results:
                all_results[result["id"]]["hybrid_score"] += 0.3
            else:
                result["hybrid_score"] = 0.3
                all_results[result["id"]] = result
        
        # Add tag results
        for result in tag_results:
            if result["id"] in all_results:
                all_results[result["id"]]["hybrid_score"] += 0.2
            else:
                result["hybrid_score"] = 0.2
                all_results[result["id"]] = result
        
        # Sort by hybrid score and return top results
        sorted_results = sorted(
            all_results.values(), 
            key=lambda x: x["hybrid_score"], 
            reverse=True
        )
        
        for result in sorted_results:
            result["search_type"] = "hybrid"
        
        return sorted_results[:limit]
    
    def _apply_filters(self, prompt: Prompt, filters: Optional[Dict]) -> bool:
        """Apply filters to a prompt."""
        if not filters:
            return True
        
        # Category filter
        if "category" in filters and prompt.category != filters["category"]:
            return False
        
        # Tech stack filter
        if "tech_stack" in filters:
            required_tech = filters["tech_stack"]
            if not prompt.tech_stack or not any(tech in prompt.tech_stack for tech in required_tech):
                return False
        
        # Difficulty filter
        if "difficulty_level" in filters and prompt.difficulty_level != filters["difficulty_level"]:
            return False
        
        # Rating filter
        if "min_rating" in filters:
            if not prompt.effectiveness_rating or prompt.effectiveness_rating < filters["min_rating"]:
                return False
        
        return True
    
    def _log_search(self, db: Session, query: str, search_type: str):
        """Log search query for analytics."""
        try:
            search_log = SearchHistory(
                query=query,
                search_type=search_type,
                results_count=0  # Will be updated after search
            )
            db.add(search_log)
            db.commit()
        except Exception as e:
            self.logger.warning(f"Failed to log search: {e}")
    
    def _get_search_suggestions(self, db: Session, query: str) -> List[str]:
        """Get search suggestions based on query and existing data."""
        suggestions = []
        
        # Get tag suggestions
        words = query.lower().split()
        for word in words:
            tag_suggestions = self.tagging_system.get_tag_suggestions(db, word, limit=3)
            suggestions.extend([tag["name"] for tag in tag_suggestions])
        
        # Remove duplicates and return
        return list(set(suggestions))[:5]
