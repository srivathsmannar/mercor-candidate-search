"""
Query processing and expansion for improved search.
"""

import re
from typing import List, Dict, Set
from loguru import logger


class QueryProcessor:
    """Process and expand search queries."""
    
    def __init__(self):
        """Initialize the query processor."""
        self.skill_synonyms = self._load_skill_synonyms()
        self.stop_words = self._load_stop_words()
    
    def _load_skill_synonyms(self) -> Dict[str, List[str]]:
        """Load skill synonyms for query expansion."""
        return {
            'python': ['py', 'python3', 'python2'],
            'javascript': ['js', 'ecmascript', 'node', 'nodejs'],
            'typescript': ['ts'],
            'machine learning': ['ml', 'artificial intelligence', 'ai'],
            'deep learning': ['dl', 'neural networks', 'nn'],
            'natural language processing': ['nlp', 'text processing'],
            'computer vision': ['cv', 'image processing'],
            'database': ['db', 'sql', 'nosql', 'data storage'],
            'frontend': ['front-end', 'ui', 'client-side'],
            'backend': ['back-end', 'server-side', 'api'],
            'fullstack': ['full-stack', 'full stack'],
            'devops': ['dev-ops', 'sre', 'site reliability'],
            'aws': ['amazon web services', 'amazon cloud'],
            'gcp': ['google cloud platform', 'google cloud'],
            'azure': ['microsoft azure', 'microsoft cloud'],
        }
    
    def _load_stop_words(self) -> Set[str]:
        """Load stop words to filter out."""
        return {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'will', 'with', 'the', 'this', 'but', 'they', 'have'
        }
    
    def process_query(self, query: str) -> str:
        """Process and normalize a search query.
        
        Args:
            query: Raw search query.
            
        Returns:
            Processed query.
        """
        # Convert to lowercase
        query = query.lower().strip()
        
        # Remove extra whitespace
        query = re.sub(r'\s+', ' ', query)
        
        return query
    
    def expand_query(self, query: str) -> str:
        """Expand query with synonyms and related terms.
        
        Args:
            query: Original query.
            
        Returns:
            Expanded query.
        """
        query = self.process_query(query)
        expanded_terms = [query]
        
        # Add synonyms for known skills
        for skill, synonyms in self.skill_synonyms.items():
            if skill in query:
                expanded_terms.extend(synonyms)
        
        # Create expanded query
        expanded_query = ' '.join(expanded_terms)
        
        logger.debug(f"Expanded query: '{query}' -> '{expanded_query}'")
        
        return expanded_query
    
    def extract_keywords(self, query: str, min_length: int = 2) -> List[str]:
        """Extract keywords from query.
        
        Args:
            query: Search query.
            min_length: Minimum length for keywords.
            
        Returns:
            List of extracted keywords.
        """
        query = self.process_query(query)
        
        # Split into words
        words = query.split()
        
        # Filter out stop words and short words
        keywords = [
            word for word in words
            if word not in self.stop_words and len(word) >= min_length
        ]
        
        return keywords
    
    def extract_requirements(self, query: str) -> Dict[str, any]:
        """Extract structured requirements from a natural language query.
        
        Args:
            query: Natural language query.
            
        Returns:
            Dictionary of extracted requirements.
        """
        requirements = {
            'skills': [],
            'experience_level': None,
            'years_experience': None,
            'location': None,
            'education': None,
        }
        
        query_lower = query.lower()
        
        # Extract skills (common tech skills)
        common_skills = [
            'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'go', 'rust',
            'react', 'angular', 'vue', 'node.js', 'django', 'flask',
            'aws', 'azure', 'gcp', 'docker', 'kubernetes',
            'machine learning', 'deep learning', 'data science'
        ]
        
        for skill in common_skills:
            if skill in query_lower:
                requirements['skills'].append(skill)
        
        # Extract experience level
        if any(word in query_lower for word in ['senior', 'sr.', 'lead']):
            requirements['experience_level'] = 'senior'
        elif any(word in query_lower for word in ['junior', 'jr.', 'entry']):
            requirements['experience_level'] = 'junior'
        elif 'mid' in query_lower:
            requirements['experience_level'] = 'mid'
        
        # Extract years of experience
        years_pattern = r'(\d+)\+?\s*(?:years?|yrs?)'
        years_match = re.search(years_pattern, query_lower)
        if years_match:
            requirements['years_experience'] = int(years_match.group(1))
        
        # Extract degree requirements
        if any(degree in query_lower for degree in ['phd', 'ph.d', 'doctorate']):
            requirements['education'] = 'phd'
        elif any(degree in query_lower for degree in ['master', 'ms', 'm.s', 'msc']):
            requirements['education'] = 'masters'
        elif any(degree in query_lower for degree in ['bachelor', 'bs', 'b.s', 'bsc']):
            requirements['education'] = 'bachelors'
        
        logger.debug(f"Extracted requirements: {requirements}")
        
        return requirements
    
    def generate_search_variants(self, query: str, max_variants: int = 3) -> List[str]:
        """Generate multiple search variants for better recall.
        
        Args:
            query: Original query.
            max_variants: Maximum number of variants to generate.
            
        Returns:
            List of query variants.
        """
        variants = [query]
        
        # Add expanded version
        expanded = self.expand_query(query)
        if expanded != query:
            variants.append(expanded)
        
        # Add keyword-only version
        keywords = self.extract_keywords(query)
        if keywords:
            keyword_query = ' '.join(keywords)
            if keyword_query not in variants:
                variants.append(keyword_query)
        
        return variants[:max_variants]


# Global query processor instance
_query_processor = None


def get_query_processor() -> QueryProcessor:
    """Get or create the global query processor instance."""
    global _query_processor
    if _query_processor is None:
        _query_processor = QueryProcessor()
    return _query_processor

