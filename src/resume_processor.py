"""
Resume processing utilities for extracting and parsing resume data.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

import PyPDF2
import pdfplumber
from docx import Document
from loguru import logger

from .models import CandidateResume, WorkExperience, Education


class ResumeProcessor:
    """Process and parse resume files."""
    
    def __init__(self):
        """Initialize the resume processor."""
        self.supported_formats = ['.pdf', '.docx', '.txt', '.json']
    
    def process_file(self, file_path: Path) -> Optional[CandidateResume]:
        """Process a resume file and extract structured data.
        
        Args:
            file_path: Path to the resume file.
            
        Returns:
            CandidateResume object or None if processing fails.
        """
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return None
        
        suffix = file_path.suffix.lower()
        
        if suffix not in self.supported_formats:
            logger.warning(f"Unsupported file format: {suffix}")
            return None
        
        try:
            if suffix == '.pdf':
                raw_text = self._extract_pdf_text(file_path)
            elif suffix == '.docx':
                raw_text = self._extract_docx_text(file_path)
            elif suffix == '.txt':
                raw_text = self._extract_txt_text(file_path)
            elif suffix == '.json':
                return self._parse_json_resume(file_path)
            else:
                return None
            
            if not raw_text:
                logger.warning(f"No text extracted from {file_path}")
                return None
            
            # Parse the raw text into structured data
            resume = self._parse_resume_text(raw_text, file_path)
            return resume
            
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {e}")
            return None
    
    def _extract_pdf_text(self, file_path: Path) -> str:
        """Extract text from PDF file."""
        try:
            text = []
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text.append(page_text)
            return "\n".join(text)
        except Exception as e:
            logger.warning(f"pdfplumber failed, trying PyPDF2: {e}")
            try:
                text = []
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text.append(page_text)
                return "\n".join(text)
            except Exception as e2:
                logger.error(f"PyPDF2 also failed: {e2}")
                return ""
    
    def _extract_docx_text(self, file_path: Path) -> str:
        """Extract text from DOCX file."""
        doc = Document(file_path)
        text = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text.append(paragraph.text)
        return "\n".join(text)
    
    def _extract_txt_text(self, file_path: Path) -> str:
        """Extract text from TXT file."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    
    def _parse_json_resume(self, file_path: Path) -> Optional[CandidateResume]:
        """Parse a JSON resume file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # If the JSON doesn't have a candidate_id, use the filename
            if 'candidate_id' not in data:
                data['candidate_id'] = file_path.stem
            
            resume = CandidateResume(**data)
            return resume
        except Exception as e:
            logger.error(f"Error parsing JSON resume: {e}")
            return None
    
    def _parse_resume_text(self, text: str, file_path: Path) -> CandidateResume:
        """Parse raw resume text into structured data.
        
        This is a simplified parser. In production, you'd use NER models
        or specialized resume parsing services.
        
        Args:
            text: Raw resume text.
            file_path: Path to the original file.
            
        Returns:
            CandidateResume object.
        """
        candidate_id = file_path.stem
        
        # Extract basic information using simple heuristics
        name = self._extract_name(text)
        email = self._extract_email(text)
        phone = self._extract_phone(text)
        skills = self._extract_skills(text)
        
        # Create a basic resume structure
        resume = CandidateResume(
            candidate_id=candidate_id,
            name=name or candidate_id,
            email=email,
            phone=phone,
            skills=skills,
            raw_text=text,
            summary=self._extract_summary(text)
        )
        
        return resume
    
    def _extract_name(self, text: str) -> Optional[str]:
        """Extract candidate name from text (first non-empty line heuristic)."""
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        if lines:
            # Assume first line is the name if it's not too long
            first_line = lines[0]
            if len(first_line) < 50 and not any(char.isdigit() for char in first_line):
                return first_line
        return None
    
    def _extract_email(self, text: str) -> Optional[str]:
        """Extract email address from text."""
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        matches = re.findall(email_pattern, text)
        return matches[0] if matches else None
    
    def _extract_phone(self, text: str) -> Optional[str]:
        """Extract phone number from text."""
        phone_pattern = r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        matches = re.findall(phone_pattern, text)
        return matches[0] if matches else None
    
    def _extract_skills(self, text: str) -> List[str]:
        """Extract skills from text using keyword matching."""
        # Common technical skills (this is a simplified list)
        common_skills = [
            'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'ruby', 'go', 'rust',
            'react', 'angular', 'vue', 'node.js', 'django', 'flask', 'spring', 'express',
            'sql', 'nosql', 'mongodb', 'postgresql', 'mysql', 'redis', 'elasticsearch',
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'git', 'ci/cd',
            'machine learning', 'deep learning', 'nlp', 'computer vision', 'tensorflow',
            'pytorch', 'scikit-learn', 'pandas', 'numpy', 'data science', 'data analysis',
            'api', 'rest', 'graphql', 'microservices', 'agile', 'scrum', 'tdd'
        ]
        
        text_lower = text.lower()
        found_skills = []
        
        for skill in common_skills:
            if skill in text_lower:
                # Capitalize properly
                found_skills.append(skill.title())
        
        return list(set(found_skills))  # Remove duplicates
    
    def _extract_summary(self, text: str) -> Optional[str]:
        """Extract a summary/objective section if present."""
        # Look for common section headers
        summary_keywords = ['summary', 'objective', 'profile', 'about']
        lines = text.split('\n')
        
        for i, line in enumerate(lines):
            line_lower = line.lower().strip()
            if any(keyword in line_lower for keyword in summary_keywords):
                # Get the next few lines as the summary
                summary_lines = []
                for j in range(i + 1, min(i + 5, len(lines))):
                    if lines[j].strip():
                        summary_lines.append(lines[j].strip())
                    else:
                        break
                
                if summary_lines:
                    return ' '.join(summary_lines)
        
        return None
    
    def batch_process(self, directory: Path) -> List[CandidateResume]:
        """Process all resume files in a directory.
        
        Args:
            directory: Directory containing resume files.
            
        Returns:
            List of successfully processed CandidateResume objects.
        """
        resumes = []
        
        if not directory.exists():
            logger.error(f"Directory not found: {directory}")
            return resumes
        
        for file_path in directory.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                logger.info(f"Processing: {file_path.name}")
                resume = self.process_file(file_path)
                if resume:
                    resumes.append(resume)
                    logger.info(f"Successfully processed: {file_path.name}")
                else:
                    logger.warning(f"Failed to process: {file_path.name}")
        
        logger.info(f"Processed {len(resumes)} resumes from {directory}")
        return resumes

