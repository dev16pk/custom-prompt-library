from typing import List, Dict, Set, Optional, Tuple
from sqlalchemy.orm import Session
from database_unified import Tag, PromptTag, Prompt
import logging
from collections import Counter
import re

class TaggingSystem:
    def __init__(self):
        """Initialize the tagging system with predefined categories and rules."""
        
        # Define tag categories and their hierarchies
        self.tag_categories = {
            'technology': {
                'programming_languages': [
                    'python', 'javascript', 'typescript', 'java', 'c++', 'c#', 
                    'go', 'rust', 'php', 'ruby', 'swift', 'kotlin', 'scala'
                ],
                'frameworks': [
                    'react', 'angular', 'vue', 'django', 'flask', 'fastapi',
                    'express', 'spring', 'laravel', 'rails', 'pytorch', 'tensorflow'
                ],
                'databases': [
                    'mysql', 'postgresql', 'mongodb', 'redis', 'sqlite', 
                    'elasticsearch', 'cassandra', 'dynamodb'
                ],
                'cloud': [
                    'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform'
                ],
                'tools': [
                    'git', 'github', 'gitlab', 'jenkins', 'webpack', 'babel'
                ]
            },
            'intent': [
                'debug', 'explain', 'implement', 'optimize', 'test', 'deploy',
                'learn', 'refactor', 'integrate', 'migrate', 'analyze'
            ],
            'complexity': [
                'beginner', 'intermediate', 'advanced', 'expert'
            ],
            'domain': [
                'web-development', 'mobile-development', 'data-science', 
                'machine-learning', 'devops', 'security', 'api-development',
                'frontend', 'backend', 'fullstack', 'database', 'ui-ux'
            ],
            'process': [
                'debugging', 'development', 'testing', 'deployment', 
                'code-review', 'documentation', 'planning', 'architecture'
            ],
            'format': [
                'code-snippet', 'explanation', 'tutorial', 'question', 
                'command', 'configuration', 'example', 'template'
            ]
        }
        
        # Auto-tagging rules based on text patterns
        self.auto_tag_patterns = {
            # Technology patterns
            'react': [r'\breact\b', r'jsx', r'usestate', r'useeffect', r'component'],
            'python': [r'\bpython\b', r'\.py\b', r'import \w+', r'def \w+', r'__init__'],
            'javascript': [r'\bjavascript\b', r'\.js\b', r'function\s*\(', r'const\s+\w+', r'var\s+\w+'],
            'sql': [r'\bselect\b', r'\binsert\b', r'\bupdate\b', r'\bdelete\b', r'\bfrom\b'],
            'css': [r'\.css\b', r'#\w+\s*{', r'\.\w+\s*{', r'color\s*:', r'background'],
            'html': [r'<\w+>', r'</\w+>', r'<!DOCTYPE', r'<html>', r'<div>'],
            
            # Intent patterns
            'debug': [r'\bbug\b', r'\berror\b', r'\bissue\b', r'\bfix\b', r'\btroubleshoot\b'],
            'optimize': [r'\boptimiz\w*', r'\bperformance\b', r'\bspeed\b', r'\befficient'],
            'learn': [r'\blearn\b', r'\btutorial\b', r'\bguide\b', r'\bhow to\b', r'\bexample'],
            'implement': [r'\bimplement\b', r'\bcreate\b', r'\bbuild\b', r'\bdevelop\b'],
            'test': [r'\btest\b', r'\btesting\b', r'unit test', r'integration test'],
            
            # Process patterns
            'api-development': [r'\bapi\b', r'\brendpoint\b', r'\brest\b', r'\bgraphql\b'],
            'database': [r'\bdatabase\b', r'\bdb\b', r'\btable\b', r'\bquery\b'],
            'frontend': [r'\bfrontend\b', r'\bui\b', r'\binterface\b', r'\buser interface'],
            'backend': [r'\bbackend\b', r'\bserver\b', r'\bapi\b', r'\bmicroservice'],
            
            # Format patterns
            'code-snippet': [r'```', r'```\w+', r'function\s*\w*\s*\(', r'class\s+\w+'],
            'command': [r'^\$', r'npm ', r'pip ', r'git ', r'docker '],
            'configuration': [r'\.json\b', r'\.yaml\b', r'\.yml\b', r'config', r'settings']
        }
    
    def auto_tag_prompt(self, text: str, existing_metadata: Optional[Dict] = None) -> List[str]:
        """
        Automatically generate tags for a prompt based on content analysis.
        Returns a list of suggested tags.
        """
        suggested_tags = set()
        text_lower = text.lower()
        
        # Add tags based on pattern matching
        for tag, patterns in self.auto_tag_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower, re.IGNORECASE):
                    suggested_tags.add(tag)
                    break
        
        # Add tags from existing metadata if provided
        if existing_metadata:
            # Add technology stack tags
            if existing_metadata.get('tech_stack'):
                suggested_tags.update(existing_metadata['tech_stack'])
            
            # Add intent tag
            if existing_metadata.get('intent'):
                suggested_tags.add(existing_metadata['intent'])
            
            # Add category tag
            if existing_metadata.get('category'):
                suggested_tags.add(existing_metadata['category'])
            
            # Add difficulty level
            if existing_metadata.get('difficulty_level'):
                suggested_tags.add(existing_metadata['difficulty_level'])
            
            # Add process flow
            if existing_metadata.get('process_flow'):
                suggested_tags.add(existing_metadata['process_flow'])
        
        # Filter out invalid tags and normalize
        valid_tags = []
        for tag in suggested_tags:
            normalized_tag = self._normalize_tag(tag)
            if self._is_valid_tag(normalized_tag):
                valid_tags.append(normalized_tag)
        
        return list(set(valid_tags))  # Remove duplicates
    
    def create_or_get_tags(self, db: Session, tag_names: List[str]) -> List[Tag]:
        """
        Create new tags or get existing ones from the database.
        Returns a list of Tag objects.
        """
        tags = []
        
        for tag_name in tag_names:
            normalized_name = self._normalize_tag(tag_name)
            
            # Check if tag already exists
            existing_tag = db.query(Tag).filter(Tag.name == normalized_name).first()
            
            if existing_tag:
                tags.append(existing_tag)
            else:
                # Create new tag
                category = self._determine_tag_category(normalized_name)
                new_tag = Tag(
                    name=normalized_name,
                    category=category,
                    usage_count=0
                )
                db.add(new_tag)
                tags.append(new_tag)
        
        try:
            db.commit()
        except Exception as e:
            logging.error(f"Error creating tags: {e}")
            db.rollback()
        
        return tags
    
    def assign_tags_to_prompt(
        self, 
        db: Session, 
        prompt_id: int, 
        tag_names: List[str],
        relevance_scores: Optional[Dict[str, float]] = None
    ) -> bool:
        """
        Assign tags to a prompt with optional relevance scores.
        Returns True if successful.
        """
        try:
            # Get or create tags
            tags = self.create_or_get_tags(db, tag_names)
            
            # Remove existing tag assignments for this prompt
            db.query(PromptTag).filter(PromptTag.prompt_id == prompt_id).delete()
            
            # Create new tag assignments
            for tag in tags:
                relevance_score = 1.0
                if relevance_scores and tag.name in relevance_scores:
                    relevance_score = relevance_scores[tag.name]
                
                prompt_tag = PromptTag(
                    prompt_id=prompt_id,
                    tag_id=tag.id,
                    relevance_score=relevance_score
                )
                db.add(prompt_tag)
                
                # Update tag usage count
                tag.usage_count += 1
            
            db.commit()
            return True
            
        except Exception as e:
            logging.error(f"Error assigning tags to prompt: {e}")
            db.rollback()
            return False

    def prompt_has_tags(self, db: Session, prompt_id: int, required_tags: List[str], match_all: bool = True) -> bool:
        """
        Check whether a prompt has required tags. If match_all is True, prompt must have all tags.
        """
        try:
            if not required_tags:
                return True
            # Normalize input tags to stored format
            normalized = [self._normalize_tag(t) for t in required_tags if t]
            if not normalized:
                return True
            # Fetch tags for prompt
            tags = db.query(Tag).join(PromptTag).filter(PromptTag.prompt_id == prompt_id).all()
            tag_names = {t.name for t in tags}
            if match_all:
                return all(t in tag_names for t in normalized)
            return any(t in tag_names for t in normalized)
        except Exception:
            return False
    
    def get_tag_suggestions(self, db: Session, partial_tag: str, limit: int = 10) -> List[Dict]:
        """
        Get tag suggestions based on partial input.
        Returns list of tag suggestions with usage counts.
        """
        try:
            # Search for tags that start with the partial input
            tags = db.query(Tag).filter(
                Tag.name.like(f"{partial_tag}%")
            ).order_by(Tag.usage_count.desc()).limit(limit).all()
            
            suggestions = []
            for tag in tags:
                suggestions.append({
                    'name': tag.name,
                    'category': tag.category,
                    'usage_count': tag.usage_count
                })
            
            return suggestions
            
        except Exception as e:
            logging.error(f"Error getting tag suggestions: {e}")
            return []
    
    def get_popular_tags(self, db: Session, category: Optional[str] = None, limit: int = 20) -> List[Dict]:
        """
        Get most popular tags, optionally filtered by category.
        """
        try:
            query = db.query(Tag).order_by(Tag.usage_count.desc())
            
            if category:
                query = query.filter(Tag.category == category)
            
            tags = query.limit(limit).all()
            
            return [{
                'name': tag.name,
                'category': tag.category,
                'usage_count': tag.usage_count
            } for tag in tags]
            
        except Exception as e:
            logging.error(f"Error getting popular tags: {e}")
            return []
    
    def search_prompts_by_tags(
        self, 
        db: Session, 
        tag_names: List[str], 
        match_all: bool = False,
        limit: int = 50
    ) -> List[Dict]:
        """
        Search for prompts that have specific tags.
        
        Args:
            tag_names: List of tag names to search for
            match_all: If True, prompts must have ALL tags. If False, prompts with ANY tag.
            limit: Maximum number of results to return
        """
        try:
            if match_all:
                # Find prompts that have ALL specified tags
                query = db.query(Prompt)
                for tag_name in tag_names:
                    query = query.join(PromptTag).join(Tag).filter(Tag.name == tag_name)
            else:
                # Find prompts that have ANY of the specified tags
                query = db.query(Prompt).join(PromptTag).join(Tag).filter(
                    Tag.name.in_(tag_names)
                ).distinct()
            
            prompts = query.limit(limit).all()
            
            results = []
            for prompt in prompts:
                # Get all tags for this prompt
                prompt_tags = db.query(Tag).join(PromptTag).filter(
                    PromptTag.prompt_id == prompt.id
                ).all()
                
                results.append({
                    'prompt': {
                        'id': prompt.id,
                        'title': prompt.title,
                        'description': prompt.description,
                        'processed_text': prompt.processed_text,
                        'usage_count': prompt.usage_count,
                        'effectiveness_rating': prompt.effectiveness_rating
                    },
                    'tags': [tag.name for tag in prompt_tags]
                })
            
            return results
            
        except Exception as e:
            logging.error(f"Error searching prompts by tags: {e}")
            return []
    
    def get_related_tags(self, db: Session, tag_name: str, limit: int = 10) -> List[Dict]:
        """
        Find tags that frequently appear together with the given tag.
        """
        try:
            # Find all prompts with the given tag
            prompts_with_tag = db.query(PromptTag).join(Tag).filter(
                Tag.name == tag_name
            ).all()
            
            if not prompts_with_tag:
                return []
            
            prompt_ids = [pt.prompt_id for pt in prompts_with_tag]
            
            # Find all other tags used with these prompts
            related_tag_counts = Counter()
            
            for prompt_id in prompt_ids:
                other_tags = db.query(Tag).join(PromptTag).filter(
                    PromptTag.prompt_id == prompt_id,
                    Tag.name != tag_name
                ).all()
                
                for tag in other_tags:
                    related_tag_counts[tag.name] += 1
            
            # Return most common related tags
            related_tags = []
            for tag_name, count in related_tag_counts.most_common(limit):
                tag = db.query(Tag).filter(Tag.name == tag_name).first()
                if tag:
                    related_tags.append({
                        'name': tag.name,
                        'category': tag.category,
                        'co_occurrence_count': count,
                        'usage_count': tag.usage_count
                    })
            
            return related_tags
            
        except Exception as e:
            logging.error(f"Error finding related tags: {e}")
            return []
    
    def _normalize_tag(self, tag: str) -> str:
        """Normalize tag name for consistency."""
        # Convert to lowercase and replace spaces/special chars with hyphens
        normalized = re.sub(r'[^\w\s-]', '', tag.lower())
        normalized = re.sub(r'\s+', '-', normalized.strip())
        normalized = re.sub(r'-+', '-', normalized)  # Remove multiple consecutive hyphens
        return normalized.strip('-')
    
    def _is_valid_tag(self, tag: str) -> bool:
        """Check if a tag is valid (not empty, not too long, etc.)."""
        if not tag or len(tag) < 2:
            return False
        if len(tag) > 50:
            return False
        if not re.match(r'^[a-z0-9-]+$', tag):
            return False
        return True
    
    def _determine_tag_category(self, tag_name: str) -> str:
        """Determine the category for a tag based on predefined categories."""
        
        # Check each category for matches
        for category, subcategories in self.tag_categories.items():
            if isinstance(subcategories, dict):
                # Handle nested categories (like technology)
                for subcategory, items in subcategories.items():
                    if tag_name in items:
                        return category
            elif isinstance(subcategories, list):
                # Handle flat categories
                if tag_name in subcategories:
                    return category
        
        # Try to infer category from tag name patterns
        if any(tech in tag_name for tech in ['js', 'py', 'java', 'cpp', 'go', 'rust']):
            return 'technology'
        elif any(intent in tag_name for intent in ['debug', 'test', 'deploy', 'learn']):
            return 'intent'
        elif any(level in tag_name for level in ['beginner', 'intermediate', 'advanced']):
            return 'complexity'
        else:
            return 'general'
    
    def update_tag_relevance_scores(self, db: Session) -> int:
        """
        Update relevance scores for all prompt-tag relationships based on usage patterns.
        Returns the number of updated relationships.
        """
        try:
            # Get all prompt-tag relationships
            prompt_tags = db.query(PromptTag).all()
            updated_count = 0
            
            for pt in prompt_tags:
                # Calculate new relevance score based on various factors
                prompt = db.query(Prompt).filter(Prompt.id == pt.prompt_id).first()
                tag = db.query(Tag).filter(Tag.id == pt.tag_id).first()
                
                if prompt and tag:
                    # Factors for relevance scoring
                    usage_factor = min(prompt.usage_count / 10.0, 1.0)  # More used prompts
                    effectiveness_factor = (prompt.effectiveness_rating or 0.0) / 5.0
                    recency_factor = self._calculate_recency_factor(prompt)
                    
                    # Calculate weighted relevance score
                    new_score = (
                        pt.relevance_score * 0.5 +  # Keep some of original score
                        usage_factor * 0.3 +
                        effectiveness_factor * 0.2
                    )
                    
                    pt.relevance_score = min(new_score, 1.0)  # Cap at 1.0
                    updated_count += 1
            
            db.commit()
            return updated_count
            
        except Exception as e:
            logging.error(f"Error updating tag relevance scores: {e}")
            db.rollback()
            return 0
    
    def _calculate_recency_factor(self, prompt: Prompt) -> float:
        """Calculate recency factor for relevance scoring."""
        from datetime import datetime, timedelta
        
        if not prompt.last_used:
            return 0.5  # Neutral score for never-used prompts
        
        days_since_use = (datetime.utcnow() - prompt.last_used).days
        
        if days_since_use <= 7:
            return 1.0
        elif days_since_use <= 30:
            return 0.8
        elif days_since_use <= 90:
            return 0.6
        else:
            return 0.4
