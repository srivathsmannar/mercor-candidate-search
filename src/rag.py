"""
RAG (Retrieval-Augmented Generation) module for enhanced search results.
"""

from typing import List, Optional
from openai import OpenAI
from loguru import logger

from .models import SearchResult, CandidateResume
from .config import settings


class RAGEnhancer:
    """Enhance search results using RAG with LLM."""
    
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """Initialize RAG enhancer.
        
        Args:
            api_key: OpenAI API key.
            model: LLM model to use.
        """
        self.api_key = api_key or settings.openai_api_key
        self.model = model or settings.llm_model
        
        if not self.api_key:
            logger.warning("No OpenAI API key provided. RAG features will be disabled.")
            self.client = None
        else:
            self.client = OpenAI(api_key=self.api_key)
            logger.info(f"RAG enhancer initialized with model: {self.model}")
    
    def enhance_results(
        self,
        query: str,
        results: List[SearchResult],
        max_results: int = 5
    ) -> List[SearchResult]:
        """Enhance search results with LLM-generated explanations.
        
        Args:
            query: Original search query.
            results: List of search results.
            max_results: Maximum number of results to enhance.
            
        Returns:
            Enhanced search results with explanations.
        """
        if not self.client:
            logger.warning("OpenAI client not initialized. Skipping RAG enhancement.")
            return results
        
        logger.info(f"Enhancing {min(len(results), max_results)} results with RAG")
        
        enhanced_results = []
        
        for i, result in enumerate(results[:max_results]):
            try:
                explanation = self.generate_match_explanation(
                    query=query,
                    candidate=result.candidate,
                    score=result.score
                )
                result.explanation = explanation
                enhanced_results.append(result)
                
            except Exception as e:
                logger.error(f"Error enhancing result {i}: {e}")
                # Keep result without explanation
                enhanced_results.append(result)
        
        # Add remaining results without enhancement
        enhanced_results.extend(results[max_results:])
        
        return enhanced_results
    
    def generate_match_explanation(
        self,
        query: str,
        candidate: CandidateResume,
        score: float
    ) -> str:
        """Generate an explanation for why a candidate matches the query.
        
        Args:
            query: Search query.
            candidate: Candidate resume.
            score: Match score.
            
        Returns:
            Explanation text.
        """
        if not self.client:
            return ""
        
        # Create prompt
        prompt = self._create_explanation_prompt(query, candidate, score)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert recruiter analyzing candidate-job matches. "
                                   "Provide concise, specific explanations for why a candidate is relevant."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=200
            )
            
            explanation = response.choices[0].message.content.strip()
            return explanation
            
        except Exception as e:
            logger.error(f"Error generating explanation: {e}")
            return ""
    
    def _create_explanation_prompt(
        self,
        query: str,
        candidate: CandidateResume,
        score: float
    ) -> str:
        """Create prompt for explanation generation."""
        
        # Build candidate summary
        candidate_summary = []
        
        if candidate.title:
            candidate_summary.append(f"Title: {candidate.title}")
        
        if candidate.summary:
            candidate_summary.append(f"Summary: {candidate.summary}")
        
        if candidate.skills:
            candidate_summary.append(f"Skills: {', '.join(candidate.skills[:10])}")
        
        if candidate.work_experience:
            exp_list = []
            for exp in candidate.work_experience[:3]:
                exp_list.append(f"- {exp.position} at {exp.company}")
            candidate_summary.append("Recent Experience:\n" + "\n".join(exp_list))
        
        if candidate.education:
            edu_list = []
            for edu in candidate.education[:2]:
                edu_list.append(f"- {edu.degree} from {edu.institution}")
            candidate_summary.append("Education:\n" + "\n".join(edu_list))
        
        candidate_text = "\n".join(candidate_summary)
        
        prompt = f"""
Query: "{query}"

Candidate Profile:
{candidate_text}

Match Score: {score:.2f}

Explain in 2-3 sentences why this candidate is a good match for the query.
Focus on the most relevant skills, experience, and qualifications that align with the search criteria.
Be specific and mention concrete evidence from their profile.
"""
        
        return prompt
    
    def summarize_candidates(
        self,
        query: str,
        candidates: List[CandidateResume],
        top_k: int = 10
    ) -> str:
        """Generate a summary of top candidates for a query.
        
        Args:
            query: Search query.
            candidates: List of candidates.
            top_k: Number of top candidates to summarize.
            
        Returns:
            Summary text.
        """
        if not self.client:
            logger.warning("OpenAI client not initialized. Cannot generate summary.")
            return ""
        
        candidates = candidates[:top_k]
        
        # Create candidate descriptions
        candidate_descriptions = []
        for i, candidate in enumerate(candidates, 1):
            desc = f"{i}. {candidate.name}"
            if candidate.title:
                desc += f" - {candidate.title}"
            if candidate.skills:
                desc += f" (Skills: {', '.join(candidate.skills[:5])})"
            candidate_descriptions.append(desc)
        
        prompt = f"""
Query: "{query}"

Top {len(candidates)} Candidates:
{chr(10).join(candidate_descriptions)}

Provide a brief summary (3-4 sentences) of the candidate pool, highlighting:
1. Common strengths across the top candidates
2. Range of experience levels
3. Key skills represented
4. Overall fit for the query
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert recruiter providing candidate pool summaries."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=300
            )
            
            summary = response.choices[0].message.content.strip()
            return summary
            
        except Exception as e:
            logger.error(f"Error generating summary: {e}")
            return ""
    
    def generate_query_suggestions(self, query: str, num_suggestions: int = 3) -> List[str]:
        """Generate alternative query suggestions.
        
        Args:
            query: Original query.
            num_suggestions: Number of suggestions to generate.
            
        Returns:
            List of suggested queries.
        """
        if not self.client:
            return []
        
        prompt = f"""
Original query: "{query}"

Generate {num_suggestions} alternative search queries that might help find relevant candidates.
Consider:
- Different phrasings
- Related skills or roles
- Broader or narrower scopes

Return only the queries, one per line.
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a search expert helping refine candidate search queries."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.8,
                max_tokens=200
            )
            
            suggestions_text = response.choices[0].message.content.strip()
            suggestions = [s.strip() for s in suggestions_text.split('\n') if s.strip()]
            
            # Remove numbering if present
            suggestions = [s.lstrip('0123456789.- ') for s in suggestions]
            
            return suggestions[:num_suggestions]
            
        except Exception as e:
            logger.error(f"Error generating suggestions: {e}")
            return []


# Global RAG enhancer instance
_rag_enhancer: Optional[RAGEnhancer] = None


def get_rag_enhancer() -> RAGEnhancer:
    """Get or create the global RAG enhancer instance."""
    global _rag_enhancer
    if _rag_enhancer is None:
        _rag_enhancer = RAGEnhancer()
    return _rag_enhancer

