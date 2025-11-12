"""
Data models and schemas for the candidate search system.
"""

from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict
from enum import Enum


class ExperienceLevel(str, Enum):
    """Experience level enumeration."""
    ENTRY = "entry"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    EXECUTIVE = "executive"


class WorkExperience(BaseModel):
    """Model for work experience."""
    model_config = ConfigDict(extra='allow')
    
    company: str
    position: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    description: Optional[str] = None
    responsibilities: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)


class Education(BaseModel):
    """Model for education."""
    model_config = ConfigDict(extra='allow')
    
    institution: str
    degree: str
    field_of_study: Optional[str] = None
    graduation_date: Optional[str] = None
    gpa: Optional[float] = None


class CandidateResume(BaseModel):
    """Complete candidate resume model."""
    model_config = ConfigDict(extra='allow')
    
    candidate_id: str
    name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    
    # Professional Info
    title: Optional[str] = None
    summary: Optional[str] = None
    experience_level: Optional[ExperienceLevel] = None
    years_of_experience: Optional[int] = None
    
    # Experience & Education
    work_experience: List[WorkExperience] = Field(default_factory=list)
    education: List[Education] = Field(default_factory=list)
    
    # Skills & Competencies
    skills: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)
    
    # Additional Info
    location: Optional[str] = None
    remote_preference: Optional[bool] = None
    
    # Metadata
    raw_text: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    def to_searchable_text(self) -> str:
        """Convert resume to searchable text representation."""
        sections = []
        
        # Name and title
        if self.name:
            sections.append(f"Name: {self.name}")
        if self.title:
            sections.append(f"Title: {self.title}")
        
        # Summary
        if self.summary:
            sections.append(f"Summary: {self.summary}")
        
        # Experience
        if self.work_experience:
            exp_text = []
            for exp in self.work_experience:
                exp_parts = [f"{exp.position} at {exp.company}"]
                if exp.description:
                    exp_parts.append(exp.description)
                if exp.responsibilities:
                    exp_parts.extend(exp.responsibilities)
                if exp.achievements:
                    exp_parts.extend(exp.achievements)
                exp_text.append(" ".join(exp_parts))
            sections.append("Experience: " + " | ".join(exp_text))
        
        # Education
        if self.education:
            edu_text = [f"{edu.degree} in {edu.field_of_study or 'N/A'} from {edu.institution}" 
                       for edu in self.education]
            sections.append("Education: " + " | ".join(edu_text))
        
        # Skills
        if self.skills:
            sections.append(f"Skills: {', '.join(self.skills)}")
        
        # Certifications
        if self.certifications:
            sections.append(f"Certifications: {', '.join(self.certifications)}")
        
        return "\n".join(sections)


class SearchQuery(BaseModel):
    """Search query model."""
    model_config = ConfigDict(extra='allow')
    
    query: str
    filters: Optional[Dict[str, Any]] = Field(default_factory=dict)
    top_k: int = Field(default=10, ge=1, le=100)
    min_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    use_reranking: bool = True
    use_rag: bool = True


class SearchResult(BaseModel):
    """Single search result."""
    model_config = ConfigDict(extra='allow')
    
    candidate_id: str
    candidate: CandidateResume
    score: float
    reranked_score: Optional[float] = None
    rank: int
    explanation: Optional[str] = None
    matched_sections: List[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    """Complete search response."""
    model_config = ConfigDict(extra='allow')
    
    query: str
    results: List[SearchResult]
    total_candidates: int
    search_time_ms: float
    metadata: Dict[str, Any] = Field(default_factory=dict)

