from typing import List, Dict, Set, Optional, Tuple
from sqlalchemy.orm import Session
from database_unified import Prompt, PromptThread
from semantic_search import SemanticSearchEngine
from datetime import datetime, timedelta
import logging

class PromptThreadClustering:
    def __init__(self, semantic_search: SemanticSearchEngine):
        """Initialize the thread clustering system."""
        self.semantic_search = semantic_search
        
        # Clustering parameters
        self.similarity_threshold = 0.65  # Minimum similarity for clustering
        self.min_cluster_size = 2  # Minimum prompts needed to form a cluster
        self.max_time_gap_hours = 48  # Maximum time gap for temporal clustering
        
    def cluster_prompts_into_threads(self, db: Session) -> Dict[str, int]:
        """
        Cluster all prompts into threads based on semantic similarity and temporal proximity.
        Returns statistics about the clustering process.
        """
        try:
            # Get all prompts (compute similarities on the fly)
            prompts = db.query(Prompt).all()
            
            if len(prompts) < 2:
                return {"total_prompts": len(prompts), "threads_created": 0}
            
            # Perform clustering
            clusters = self._perform_semantic_clustering(db, prompts)
            
            # Refine clusters with temporal information
            refined_clusters = self._refine_with_temporal_clustering(clusters)
            
            # Create thread records in database
            threads_created = self._create_thread_records(db, refined_clusters)
            
            return {
                "total_prompts": len(prompts),
                "threads_created": threads_created,
                "clustered_prompts": sum(len(cluster) for cluster in refined_clusters),
                "unclustered_prompts": len(prompts) - sum(len(cluster) for cluster in refined_clusters)
            }
            
        except Exception as e:
            logging.error(f"Error in prompt clustering: {e}")
            return {"error": str(e)}
    
    def find_thread_for_new_prompt(self, db: Session, prompt_id: int) -> Optional[int]:
        """
        Find the best thread for a new prompt, or return None if it should start a new thread.
        Returns thread_id if a suitable thread is found.
        """
        try:
            # Get the new prompt
            new_prompt = db.query(Prompt).filter(Prompt.id == prompt_id).first()
            if not new_prompt:
                return None
            
            # Find similar prompts using semantic search
            similar_prompts = self.semantic_search.find_similar_prompts_for_clustering(
                db, prompt_id, self.similarity_threshold
            )
            
            if not similar_prompts:
                return None
            
            # Group similar prompts by their threads
            thread_candidates = {}
            for similar_prompt, similarity_score in similar_prompts:
                if similar_prompt.threads:
                    for thread in similar_prompt.threads:
                        if thread.id not in thread_candidates:
                            thread_candidates[thread.id] = []
                        thread_candidates[thread.id].append((similar_prompt, similarity_score))
            
            if not thread_candidates:
                return None
            
            # Find the best thread based on multiple factors
            best_thread_id = self._select_best_thread(
                new_prompt, thread_candidates, db
            )
            
            return best_thread_id
            
        except Exception as e:
            logging.error(f"Error finding thread for new prompt: {e}")
            return None
    
    def create_new_thread(
        self, 
        db: Session, 
        initial_prompt_ids: List[int],
        thread_name: Optional[str] = None,
        description: Optional[str] = None
    ) -> Optional[int]:
        """
        Create a new thread with specified prompts.
        Returns the thread_id if successful.
        """
        try:
            # Get the prompts
            prompts = db.query(Prompt).filter(Prompt.id.in_(initial_prompt_ids)).all()
            
            if not prompts:
                return None
            
            # Generate thread name and description if not provided
            if not thread_name:
                thread_name = self._generate_thread_name(prompts)
            
            if not description:
                description = self._generate_thread_description(prompts)
            
            # Determine thread category
            category = self._determine_thread_category(prompts)
            
            # Create the thread
            new_thread = PromptThread(
                name=thread_name,
                description=description,
                category=category
            )
            
            db.add(new_thread)
            db.flush()  # Get the ID
            
            # Add prompts to the thread
            for prompt in prompts:
                prompt.threads.append(new_thread)
            
            db.commit()
            return new_thread.id
            
        except Exception as e:
            logging.error(f"Error creating new thread: {e}")
            db.rollback()
            return None
    
    def update_thread_clustering(self, db: Session, thread_id: int) -> bool:
        """
        Re-evaluate and update clustering for a specific thread.
        Useful when prompts are added or removed from a thread.
        """
        try:
            # Get the thread and its prompts
            thread = db.query(PromptThread).filter(PromptThread.id == thread_id).first()
            if not thread:
                return False
            
            prompts = thread.prompts
            if len(prompts) < 2:
                return True  # Nothing to cluster
            
            # Check if any prompts should be removed based on similarity to base prompt
            base = prompts[0]
            base_similars = {p.id: score for p, score in self.semantic_search.find_similar_prompts_for_clustering(db, base.id, self.similarity_threshold * 0.8)}
            outliers = [p for p in prompts if p.id != base.id and base_similars.get(p.id, 0.0) < self.similarity_threshold * 0.5]
            
            # Remove outliers from the thread
            for outlier_prompt in outliers:
                thread.prompts.remove(outlier_prompt)
            
            # Update thread metadata
            thread.description = self._generate_thread_description(thread.prompts)
            thread.category = self._determine_thread_category(thread.prompts)
            
            db.commit()
            return True
            
        except Exception as e:
            logging.error(f"Error updating thread clustering: {e}")
            db.rollback()
            return False
    
    def get_thread_recommendations(self, db: Session, prompt_text: str) -> List[Dict]:
        """
        Get thread recommendations for a given prompt text.
        Returns list of thread suggestions with relevance scores.
        """
        try:
            # Get all threads and compute simple similarity vs thread's first prompt
            threads = db.query(PromptThread).all()
            thread_recommendations = []
            
            for thread in threads:
                if not thread.prompts:
                    continue
                
                base_prompt = thread.prompts[0]
                try:
                    candidates = self.semantic_search.find_similar_prompts_for_clustering(db, base_prompt.id, 0.0)
                    similarity = 0.0
                    for p, s in candidates:
                        if p.processed_text == prompt_text or p.original_text == prompt_text:
                            similarity = s
                            break
                except Exception:
                    similarity = 0.0
                
                if similarity >= 0.3:  # Minimum relevance threshold
                    thread_recommendations.append({
                        'thread_id': thread.id,
                        'name': thread.name,
                        'description': thread.description,
                        'category': thread.category,
                        'prompt_count': len(thread.prompts),
                        'similarity_score': float(similarity),
                        'created_at': thread.created_at
                    })
            
            # Sort by similarity score
            thread_recommendations.sort(key=lambda x: x['similarity_score'], reverse=True)
            return thread_recommendations[:10]  # Return top 10
            
        except Exception as e:
            logging.error(f"Error getting thread recommendations: {e}")
            return []
    
    def _get_prompts_with_embeddings(self, db: Session):
        """Deprecated in lightweight mode."""
        return []
    
    def _perform_semantic_clustering(self, db: Session, prompts: List[Prompt]) -> List[List[Prompt]]:
        """Simple greedy clustering based on pairwise similarity threshold."""
        try:
            clusters: List[List[Prompt]] = []
            visited = set()
            for p in prompts:
                if p.id in visited:
                    continue
                group = [p]
                visited.add(p.id)
                sims = self.semantic_search.find_similar_prompts_for_clustering(db, p.id, self.similarity_threshold)
                for sp, score in sims:
                    if sp.id not in visited:
                        visited.add(sp.id)
                        group.append(sp)
                if len(group) >= self.min_cluster_size:
                    clusters.append(group)
            return clusters
        except Exception as e:
            logging.error(f"Error in semantic clustering: {e}")
            return []
    
    def _refine_with_temporal_clustering(self, semantic_clusters: List[List[Prompt]]) -> List[List[Prompt]]:
        """Refine semantic clusters by considering temporal proximity."""
        refined_clusters = []
        
        for cluster in semantic_clusters:
            if len(cluster) <= 1:
                refined_clusters.append(cluster)
                continue
            
            # Sort prompts by creation time
            cluster.sort(key=lambda p: p.created_at)
            
            # Split cluster based on time gaps
            current_subcluster = [cluster[0]]
            
            for i in range(1, len(cluster)):
                time_gap = (cluster[i].created_at - cluster[i-1].created_at).total_seconds() / 3600
                
                if time_gap <= self.max_time_gap_hours:
                    current_subcluster.append(cluster[i])
                else:
                    # Start new subcluster if time gap is too large
                    if len(current_subcluster) >= self.min_cluster_size:
                        refined_clusters.append(current_subcluster)
                    current_subcluster = [cluster[i]]
            
            # Add the last subcluster
            if len(current_subcluster) >= self.min_cluster_size:
                refined_clusters.append(current_subcluster)
        
        return refined_clusters
    
    def _create_thread_records(self, db: Session, clusters: List[List[Prompt]]) -> int:
        """Create thread records in the database for each cluster."""
        threads_created = 0
        
        try:
            for cluster in clusters:
                if len(cluster) < self.min_cluster_size:
                    continue
                
                # Generate thread metadata
                thread_name = self._generate_thread_name(cluster)
                description = self._generate_thread_description(cluster)
                category = self._determine_thread_category(cluster)
                
                # Create thread
                new_thread = PromptThread(
                    name=thread_name,
                    description=description,
                    category=category
                )
                
                db.add(new_thread)
                db.flush()  # Get the ID
                
                # Add prompts to thread
                for prompt in cluster:
                    prompt.threads.append(new_thread)
                
                threads_created += 1
            
            db.commit()
            return threads_created
            
        except Exception as e:
            logging.error(f"Error creating thread records: {e}")
            db.rollback()
            return 0
    
    def _generate_thread_name(self, prompts: List[Prompt]) -> str:
        """Generate a descriptive name for a thread based on its prompts."""
        if not prompts:
            return "Untitled Thread"
        
        # Find common themes in titles
        common_words = self._find_common_words([p.title for p in prompts if p.title])
        
        if common_words:
            # Use most common meaningful words
            meaningful_words = [word for word in common_words if len(word) > 3]
            if meaningful_words:
                return " ".join(meaningful_words[:3]).title() + " Discussion"
        
        # Fallback: use the most recent prompt's title
        latest_prompt = max(prompts, key=lambda p: p.created_at)
        if latest_prompt.title:
            return latest_prompt.title[:50] + "..." if len(latest_prompt.title) > 50 else latest_prompt.title
        
        return f"Thread with {len(prompts)} prompts"
    
    def _generate_thread_description(self, prompts: List[Prompt]) -> str:
        """Generate a description for a thread based on its prompts."""
        if not prompts:
            return "Empty thread"
        
        # Collect common themes
        intents = [p.intent for p in prompts if p.intent]
        categories = [p.category for p in prompts if p.category]
        tech_stacks = []
        for p in prompts:
            if p.tech_stack:
                tech_stacks.extend(p.tech_stack)
        
        description_parts = []
        
        # Add intent information
        if intents:
            most_common_intent = max(set(intents), key=intents.count)
            description_parts.append(f"Focused on {most_common_intent}")
        
        # Add technology information
        if tech_stacks:
            common_tech = list(set(tech_stacks))[:3]  # Top 3 technologies
            description_parts.append(f"involving {', '.join(common_tech)}")
        
        # Add temporal information
        time_span = max(prompts, key=lambda p: p.created_at).created_at - min(prompts, key=lambda p: p.created_at).created_at
        days = time_span.days
        if days > 0:
            description_parts.append(f"spanning {days} days")
        
        base_description = "Thread " + ", ".join(description_parts) if description_parts else "Collection of related prompts"
        return f"{base_description}. Contains {len(prompts)} prompts."
    
    def _determine_thread_category(self, prompts: List[Prompt]) -> str:
        """Determine the category for a thread based on its prompts."""
        if not prompts:
            return "general"
        
        categories = [p.category for p in prompts if p.category]
        if categories:
            # Return the most common category
            return max(set(categories), key=categories.count)
        
        return "general"
    
    def _find_common_words(self, texts: List[str]) -> List[str]:
        """Find common words across multiple texts."""
        if not texts:
            return []
        
        # Count word frequency across all texts
        word_counts = {}
        for text in texts:
            words = text.lower().split()
            for word in words:
                # Clean word
                clean_word = ''.join(c for c in word if c.isalnum())
                if len(clean_word) > 2:  # Ignore very short words
                    word_counts[clean_word] = word_counts.get(clean_word, 0) + 1
        
        # Return words that appear in multiple texts
        common_words = [word for word, count in word_counts.items() if count > 1]
        return sorted(common_words, key=lambda w: word_counts[w], reverse=True)
    
    def _select_best_thread(
        self, 
        new_prompt: Prompt, 
        thread_candidates: Dict[int, List[Tuple[Prompt, float]]], 
        db: Session
    ) -> Optional[int]:
        """Select the best thread for a new prompt from candidates."""
        thread_scores = {}
        
        for thread_id, similar_prompts in thread_candidates.items():
            # Calculate average similarity score
            avg_similarity = sum(score for _, score in similar_prompts) / len(similar_prompts)
            
            # Get thread information
            thread = db.query(PromptThread).filter(PromptThread.id == thread_id).first()
            if not thread:
                continue
            
            # Calculate additional scoring factors
            recency_score = self._calculate_thread_recency_score(thread)
            size_penalty = min(len(thread.prompts) / 10.0, 0.2)  # Penalty for very large threads
            
            # Combined score
            final_score = avg_similarity + recency_score - size_penalty
            thread_scores[thread_id] = final_score
        
        if not thread_scores:
            return None
        
        # Return thread with highest score, if above minimum threshold
        best_thread_id = max(thread_scores, key=thread_scores.get)
        best_score = thread_scores[best_thread_id]
        
        return best_thread_id if best_score >= 0.6 else None
    
    def _calculate_thread_recency_score(self, thread: PromptThread) -> float:
        """Calculate recency score for a thread based on recent activity."""
        if not thread.prompts:
            return 0.0
        
        # Find most recent prompt in thread
        most_recent = max(thread.prompts, key=lambda p: p.last_used or p.created_at)
        reference_date = most_recent.last_used or most_recent.created_at
        
        days_old = (datetime.utcnow() - reference_date).days
        
        if days_old <= 1:
            return 0.3
        elif days_old <= 7:
            return 0.2
        elif days_old <= 30:
            return 0.1
        else:
            return 0.0
    
    def _calculate_thread_centroid(self, db: Session, prompts: List[Prompt]) -> Optional[List[float]]:
        """Deprecated in lightweight mode."""
        return None
    
    def _calculate_pairwise_similarities(self, prompt_embeddings):
        return []
    
    def _identify_outliers(self, prompt_embeddings, similarities) -> List[Prompt]:
        return []
