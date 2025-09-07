"""
Document processing utilities for extracting text from various file formats.
Supports PDF, DOCX, XLSX, PPTX, and TXT files.
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
import tempfile

# Document processing imports
import fitz  # PyMuPDF for PDF
from docx import Document  # python-docx for Word
from openpyxl import load_workbook  # openpyxl for Excel
from pptx import Presentation  # python-pptx for PowerPoint

from ..config import config

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Handles extraction of text content from various document formats."""
    
    def __init__(self):
        self.supported_extensions = config.document.supported_extensions
        
    def is_supported_file(self, file_path: Union[str, Path]) -> bool:
        """Check if the file extension is supported."""
        file_path = Path(file_path)
        return file_path.suffix.lower() in self.supported_extensions
    
    def extract_text(self, file_path: Union[str, Path]) -> Dict[str, Union[str, List[str]]]:
        """
        Extract text from a document file.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dictionary containing:
            - 'text': Full extracted text
            - 'metadata': File metadata (name, size, type, etc.)
            - 'pages': List of page texts (for multi-page documents)
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
            
        if not self.is_supported_file(file_path):
            raise ValueError(f"Unsupported file type: {file_path.suffix}")
            
        # Get file metadata
        metadata = self._get_file_metadata(file_path)
        
        # Extract text based on file type
        extension = file_path.suffix.lower()
        
        try:
            if extension == '.pdf':
                result = self._extract_from_pdf(file_path)
            elif extension == '.docx':
                result = self._extract_from_docx(file_path)
            elif extension == '.xlsx':
                result = self._extract_from_xlsx(file_path)
            elif extension == '.pptx':
                result = self._extract_from_pptx(file_path)
            elif extension == '.txt':
                result = self._extract_from_txt(file_path)
            else:
                raise ValueError(f"Unsupported file type: {extension}")
                
            result['metadata'] = metadata
            return result
            
        except Exception as e:
            logger.error(f"Error processing {file_path}: {str(e)}")
            raise RuntimeError(f"Failed to process document: {str(e)}")
    
    def _get_file_metadata(self, file_path: Path) -> Dict:
        """Extract basic file metadata."""
        stat = file_path.stat()
        return {
            'filename': file_path.name,
            'file_size': stat.st_size,
            'file_type': file_path.suffix.lower(),
            'modification_time': stat.st_mtime
        }
    
    def _extract_from_pdf(self, file_path: Path) -> Dict:
        """Extract text from PDF using PyMuPDF."""
        pages = []
        full_text = ""
        
        with fitz.open(file_path) as doc:
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                page_text = page.get_text()
                pages.append(page_text)
                full_text += page_text + "\n"
        
        return {
            'text': full_text.strip(),
            'pages': pages,
            'page_count': len(pages)
        }
    
    def _extract_from_docx(self, file_path: Path) -> Dict:
        """Extract text from Word document."""
        doc = Document(file_path)
        
        paragraphs = []
        full_text = ""
        
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                paragraphs.append(paragraph.text)
                full_text += paragraph.text + "\n"
        
        return {
            'text': full_text.strip(),
            'pages': paragraphs,  # Using paragraphs as "pages"
            'page_count': len(paragraphs)
        }
    
    def _extract_from_xlsx(self, file_path: Path) -> Dict:
        """Extract text from Excel spreadsheet."""
        workbook = load_workbook(file_path, data_only=True)
        
        sheets_text = []
        full_text = ""
        
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            sheet_text = f"=== Sheet: {sheet_name} ===\n"
            
            for row in sheet.iter_rows(values_only=True):
                row_text = []
                for cell in row:
                    if cell is not None:
                        row_text.append(str(cell))
                
                if row_text:  # Only add non-empty rows
                    sheet_text += " | ".join(row_text) + "\n"
            
            sheets_text.append(sheet_text)
            full_text += sheet_text + "\n"
        
        return {
            'text': full_text.strip(),
            'pages': sheets_text,
            'page_count': len(sheets_text)
        }
    
    def _extract_from_pptx(self, file_path: Path) -> Dict:
        """Extract text from PowerPoint presentation."""
        prs = Presentation(file_path)
        
        slides_text = []
        full_text = ""
        
        for slide_num, slide in enumerate(prs.slides, 1):
            slide_text = f"=== Slide {slide_num} ===\n"
            
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_text += shape.text + "\n"
            
            slides_text.append(slide_text)
            full_text += slide_text + "\n"
        
        return {
            'text': full_text.strip(),
            'pages': slides_text,
            'page_count': len(slides_text)
        }
    
    def _extract_from_txt(self, file_path: Path) -> Dict:
        """Extract text from plain text file."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            content = file.read()
        
        # Split into "pages" by double newlines or every 1000 characters
        pages = []
        if '\n\n' in content:
            pages = content.split('\n\n')
        else:
            # Split by character count for very long single paragraphs
            chunk_size = 1000
            pages = [content[i:i+chunk_size] for i in range(0, len(content), chunk_size)]
        
        return {
            'text': content,
            'pages': [page.strip() for page in pages if page.strip()],
            'page_count': len(pages)
        }
    
    def process_uploaded_file(self, uploaded_file, save_path: Optional[Path] = None) -> Dict:
        """
        Process an uploaded file (typically from Streamlit file uploader).
        
        Args:
            uploaded_file: Streamlit uploaded file object
            save_path: Optional path to save the file
            
        Returns:
            Extracted text and metadata
        """
        if save_path is None:
            # Create temporary file
            suffix = Path(uploaded_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                temp_path = Path(tmp_file.name)
        else:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'wb') as f:
                f.write(uploaded_file.getvalue())
            temp_path = save_path
        
        try:
            result = self.extract_text(temp_path)
            result['metadata']['original_filename'] = uploaded_file.name
            return result
        finally:
            # Clean up temporary file if it was created
            if save_path is None and temp_path.exists():
                temp_path.unlink()


def create_document_processor() -> DocumentProcessor:
    """Factory function to create a document processor."""
    return DocumentProcessor()