import re
import nltk
from typing import List, Dict, Set, Optional, Tuple
import json
from datetime import datetime
import logging

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass

class PromptProcessor:
    def __init__(self):
        """Initialize the prompt processor with NLP models and patterns."""
        self.nlp = None
        self._spacy_explain = None
        try:
            # Lazy import spaCy to avoid hard dependency
            import importlib
            spacy_mod = importlib.import_module("spacy")
            try:
                self.nlp = spacy_mod.load("en_core_web_sm")
            except Exception:
                logging.warning("spaCy model not found. Some features may be limited.")
                self.nlp = None
            self._spacy_explain = getattr(spacy_mod, "explain", None)
        except Exception:
            logging.warning("spaCy not installed. Entity extraction disabled.")
            self.nlp = None
            self._spacy_explain = None
        
        # Define technology patterns
        self.tech_patterns = {
            'programming_languages': [
                'python', 'javascript', 'java', 'c\\+\\+', 'c#', 'typescript', 'go', 'rust',
                'php', 'ruby', 'swift', 'kotlin', 'scala', 'r', 'matlab', 'perl'
            ],
            'frameworks': [
                'react', 'angular', 'vue', 'django', 'flask', 'fastapi', 'express',
                'spring', 'laravel', 'rails', 'pytorch', 'tensorflow', 'scikit-learn',
                'pandas', 'numpy', 'opencv', 'selenium', 'jest', 'pytest'
            ],
            'databases': [
                'mysql', 'postgresql', 'mongodb', 'redis', 'sqlite', 'oracle',
                'cassandra', 'elasticsearch', 'dynamodb', 'firebase'
            ],
            'cloud_platforms': [
                'aws', 'azure', 'gcp', 'google cloud', 'heroku', 'vercel', 'netlify',
                'docker', 'kubernetes', 'terraform'
            ],
            'tools': [
                'git', 'github', 'gitlab', 'jenkins', 'circleci', 'travis',
                'webpack', 'babel', 'eslint', 'prettier', 'postman', 'insomnia'
            ]
        }
        
        # Define intent patterns
        self.intent_patterns = {
            'debug': [
                'debug', 'fix', 'error', 'bug', 'issue', 'problem', 'troubleshoot',
                'not working', 'broken', 'crash', 'exception', 'failure'
            ],
            'explain': [
                'explain', 'understand', 'how does', 'what is', 'meaning',
                'concept', 'clarify', 'definition', 'purpose'
            ],
            'implement': [
                'implement', 'create', 'build', 'develop', 'make', 'write',
                'code', 'function', 'feature', 'component'
            ],
            'optimize': [
                'optimize', 'improve', 'performance', 'speed up', 'efficient',
                'faster', 'better', 'enhance', 'refactor'
            ],
            'test': [
                'test', 'testing', 'unit test', 'integration test', 'mock',
                'verify', 'validate', 'check'
            ],
            'deploy': [
                'deploy', 'deployment', 'production', 'release', 'publish',
                'host', 'server', 'launch'
            ],
            'learn': [
                'learn', 'tutorial', 'guide', 'example', 'practice',
                'beginner', 'introduction', 'getting started'
            ]
        }
        
        # Common stopwords for cleaning
        try:
            from nltk.corpus import stopwords
            self.stopwords = set(stopwords.words('english'))
        except:
            self.stopwords = {
                'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being'
            }
    
    def clean_and_process_prompt(self, raw_prompt: str) -> Dict[str, str]:
        """
        Clean and process a raw prompt to extract meaningful content.
        Returns processed text and metadata.
        """
        try:
            # Basic cleaning
            cleaned = self._basic_cleaning(raw_prompt)
            
            # Extract and clean the core prompt
            processed_text = self._extract_core_prompt(cleaned)
            
            # Generate title if not present
            title = self._generate_title(processed_text)
            
            # Extract description/summary
            description = self._generate_description(processed_text)
            
            return {
                'processed_text': processed_text,
                'title': title,
                'description': description,
                'original_length': len(raw_prompt),
                'processed_length': len(processed_text),
                'cleaning_applied': True
            }
            
        except Exception as e:
            logging.error(f"Error processing prompt: {e}")
            return {
                'processed_text': raw_prompt,
                'title': raw_prompt[:50] + "..." if len(raw_prompt) > 50 else raw_prompt,
                'description': "Auto-generated from raw prompt",
                'original_length': len(raw_prompt),
                'processed_length': len(raw_prompt),
                'cleaning_applied': False
            }
    
    def _basic_cleaning(self, text: str) -> str:
        """Apply basic text cleaning."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\:\;\-\(\)\[\]\{\}\"\'\/]', '', text)
        
        # Fix common formatting issues
        text = re.sub(r'\.{2,}', '...', text)  # Multiple dots to ellipsis
        text = re.sub(r'\?{2,}', '?', text)    # Multiple question marks
        text = re.sub(r'\!{2,}', '!', text)    # Multiple exclamation marks
        
        return text
    
    def _extract_core_prompt(self, text: str) -> str:
        """Extract the core prompt content, removing noise and meta-text."""
        lines = text.split('\n')
        core_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Skip meta lines (timestamps, user names, etc.)
            if self._is_meta_line(line):
                continue
            
            # Skip very short lines that are likely noise
            if len(line) < 10:
                continue
            
            core_lines.append(line)
        
        return ' '.join(core_lines)
    
    def _is_meta_line(self, line: str) -> bool:
        """Check if a line contains meta information rather than prompt content."""
        meta_patterns = [
            r'^\d{1,2}:\d{2}',  # timestamps
            r'^user:', r'^assistant:', r'^ai:', r'^bot:',  # role indicators
            r'^\[.*\]$',  # bracketed meta info
            r'^>\s',  # quoted text indicators
            r'^#{1,6}\s',  # markdown headers
        ]
        
        for pattern in meta_patterns:
            if re.match(pattern, line.lower()):
                return True
        
        return False
    
    def _generate_title(self, text: str) -> str:
        """Generate a meaningful title from the processed text."""
        # Try to extract the first sentence as title
        sentences = re.split(r'[.!?]+', text)
        if sentences and len(sentences[0].strip()) > 0:
            first_sentence = sentences[0].strip()
            if len(first_sentence) <= 100:
                return first_sentence
            else:
                # Truncate to first 100 characters at word boundary
                words = first_sentence.split()
                title = ""
                for word in words:
                    if len(title + word) <= 97:
                        title += word + " "
                    else:
                        break
                return title.strip() + "..."
        
        # Fallback: use first 50 characters
        return text[:50].strip() + "..." if len(text) > 50 else text.strip()
    
    def _generate_description(self, text: str) -> str:
        """Generate a description/summary of the prompt."""
        if len(text) <= 200:
            return text
        
        # Extract first few sentences up to 200 characters
        sentences = re.split(r'[.!?]+', text)
        description = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            if len(description + sentence) <= 197:
                description += sentence + ". "
            else:
                break
        
        return description.strip() + "..." if description else text[:200] + "..."
    
    def extract_metadata(self, text: str) -> Dict:
        """Extract metadata including keywords, tech stack, intent, etc."""
        try:
            metadata = {
                'keywords': self._extract_keywords(text),
                'tech_stack': self._extract_tech_stack(text),
                'intent': self._detect_intent(text),
                'category': self._categorize_prompt(text),
                'process_flow': self._detect_process_flow(text),
                'difficulty_level': self._estimate_difficulty(text),
                'entities': self._extract_entities(text) if self.nlp else []
            }
            
            return metadata
            
        except Exception as e:
            logging.error(f"Error extracting metadata: {e}")
            return {
                'keywords': [],
                'tech_stack': [],
                'intent': 'general',
                'category': 'general',
                'process_flow': 'general',
                'difficulty_level': 'intermediate',
                'entities': []
            }
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract important keywords from the text."""
        # Convert to lowercase for processing
        text_lower = text.lower()
        
        # Extract words (remove stopwords and very short words)
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text_lower)
        keywords = [word for word in words if word not in self.stopwords]
        
        # Count frequency and get top keywords
        word_freq = {}
        for word in keywords:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        # Sort by frequency and return top keywords
        sorted_keywords = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, freq in sorted_keywords[:15]]  # Top 15 keywords
    
    def _extract_tech_stack(self, text: str) -> List[str]:
        """Extract technology stack mentions from the text."""
        text_lower = text.lower()
        found_tech = []
        
        for category, tech_list in self.tech_patterns.items():
            for tech in tech_list:
                pattern = r'\b' + re.escape(tech) + r'\b'
                if re.search(pattern, text_lower):
                    found_tech.append(tech)
        
        return list(set(found_tech))  # Remove duplicates
    
    def _detect_intent(self, text: str) -> str:
        """Detect the primary intent of the prompt."""
        text_lower = text.lower()
        intent_scores = {}
        
        for intent, patterns in self.intent_patterns.items():
            score = 0
            for pattern in patterns:
                # Count occurrences of each pattern
                matches = len(re.findall(r'\b' + re.escape(pattern) + r'\b', text_lower))
                score += matches
            
            if score > 0:
                intent_scores[intent] = score
        
        if intent_scores:
            # Return intent with highest score
            return max(intent_scores, key=intent_scores.get)
        
        return 'general'
    
    def _categorize_prompt(self, text: str) -> str:
        """Categorize the prompt into broad categories."""
        text_lower = text.lower()
        
        categories = {
            'development': ['code', 'programming', 'development', 'coding', 'build', 'create'],
            'debugging': ['debug', 'error', 'bug', 'fix', 'issue', 'problem'],
            'learning': ['learn', 'tutorial', 'explain', 'understand', 'guide'],
            'optimization': ['optimize', 'performance', 'improve', 'efficient'],
            'testing': ['test', 'testing', 'unit test', 'integration'],
            'deployment': ['deploy', 'production', 'server', 'host'],
            'design': ['design', 'architecture', 'pattern', 'structure'],
            'data': ['data', 'database', 'sql', 'analytics', 'visualization']
        }
        
        category_scores = {}
        for category, keywords in categories.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            if score > 0:
                category_scores[category] = score
        
        if category_scores:
            return max(category_scores, key=category_scores.get)
        
        return 'general'
    
    def _detect_process_flow(self, text: str) -> str:
        """Detect the type of process flow described in the prompt."""
        text_lower = text.lower()
        
        flows = {
            'debugging': ['debug', 'troubleshoot', 'diagnose', 'trace', 'log'],
            'development': ['develop', 'implement', 'code', 'build', 'create'],
            'testing': ['test', 'verify', 'validate', 'check', 'assert'],
            'deployment': ['deploy', 'release', 'publish', 'launch'],
            'analysis': ['analyze', 'examine', 'investigate', 'study'],
            'optimization': ['optimize', 'improve', 'refactor', 'enhance'],
            'integration': ['integrate', 'connect', 'combine', 'merge'],
            'migration': ['migrate', 'upgrade', 'convert', 'transform']
        }
        
        for flow, keywords in flows.items():
            if any(keyword in text_lower for keyword in keywords):
                return flow
        
        return 'general'
    
    def _estimate_difficulty(self, text: str) -> str:
        """Estimate the difficulty level of the prompt."""
        text_lower = text.lower()
        
        beginner_indicators = [
            'beginner', 'basic', 'simple', 'easy', 'start', 'first', 'hello world',
            'introduction', 'tutorial', 'getting started'
        ]
        
        advanced_indicators = [
            'advanced', 'complex', 'optimization', 'performance', 'architecture',
            'scalability', 'enterprise', 'production', 'distributed', 'microservices'
        ]
        
        beginner_score = sum(1 for indicator in beginner_indicators if indicator in text_lower)
        advanced_score = sum(1 for indicator in advanced_indicators if indicator in text_lower)
        
        if beginner_score > advanced_score:
            return 'beginner'
        elif advanced_score > beginner_score:
            return 'advanced'
        else:
            return 'intermediate'
    
    def _extract_entities(self, text: str) -> List[Dict]:
        """Extract named entities using spaCy."""
        if not self.nlp:
            return []
        
        try:
            doc = self.nlp(text)
            entities = []
            
            for ent in doc.ents:
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'description': self._spacy_explain(ent.label_) if self._spacy_explain else None
                })
            
            return entities
            
        except Exception as e:
            logging.warning(f"Error extracting entities: {e}")
            return []
    
    def is_prompt_valid(self, text: str) -> Tuple[bool, str]:
        """
        Validate if a prompt is meaningful and worth storing.
        Returns (is_valid, reason).
        """
        if not text or not text.strip():
            return False, "Empty prompt"
        
        if len(text.strip()) < 10:
            return False, "Prompt too short"
        
        if len(text) > 10000:
            return False, "Prompt too long"
        
        # Check if it's mostly gibberish (too many special characters)
        special_char_ratio = len(re.findall(r'[^\w\s]', text)) / len(text)
        if special_char_ratio > 0.3:
            return False, "Too many special characters"
        
        # Check if it has meaningful words
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        if len(words) < 3:
            return False, "Not enough meaningful words"
        
        return True, "Valid prompt"
