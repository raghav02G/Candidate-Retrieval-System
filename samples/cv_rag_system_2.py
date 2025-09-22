import os
import logging
import time
from pathlib import Path
from typing import Optional, Tuple, Dict
import tempfile
import subprocess

# Enhanced text extraction libraries
import PyPDF2
from docx import Document
import docx2txt  # Better DOCX extraction
import pdfplumber  # Better PDF extraction
from pdf2image import convert_from_path
import pytesseract  # OCR for image-based PDFs
from PIL import Image
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

class ImprovedTextExtractor:
    """Enhanced text extraction with multiple fallback methods"""
    
    def __init__(self):
        self.min_text_length = 100  # Minimum text length to consider valid
        self.ocr_available = self._check_ocr_availability()
    
    def _check_ocr_availability(self) -> bool:
        """Check if Tesseract OCR is available"""
        try:
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            logger.warning("Tesseract OCR not available. Install for better PDF processing.")
            return False
    
    def extract_text_from_pdf(self, file_path: str) -> Tuple[str, str]:
        """
        Extract text from PDF using multiple methods
        Returns: (text, method_used)
        """
        methods_tried = []
        
        # Method 1: pdfplumber (best for most PDFs)
        try:
            import pdfplumber
            with pdfplumber.open(file_path) as pdf:
                text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                
                if len(text.strip()) >= self.min_text_length:
                    return text.strip(), "pdfplumber"
                methods_tried.append("pdfplumber")
        except Exception as e:
            logger.debug(f"pdfplumber failed: {e}")
            methods_tried.append("pdfplumber (failed)")
        
        # Method 2: PyPDF2 (fallback)
        try:
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                
                if len(text.strip()) >= self.min_text_length:
                    return text.strip(), "PyPDF2"
                methods_tried.append("PyPDF2")
        except Exception as e:
            logger.debug(f"PyPDF2 failed: {e}")
            methods_tried.append("PyPDF2 (failed)")
        
        # Method 3: OCR for image-based PDFs
        if self.ocr_available:
            try:
                # Convert PDF pages to images
                images = convert_from_path(file_path, first_page=1, last_page=3)  # Only first 3 pages
                text = ""
                
                for i, image in enumerate(images):
                    # Use OCR to extract text
                    page_text = pytesseract.image_to_string(image)
                    if page_text:
                        text += f"Page {i+1}:\n{page_text}\n\n"
                
                if len(text.strip()) >= self.min_text_length:
                    return text.strip(), "OCR"
                methods_tried.append("OCR")
            except Exception as e:
                logger.debug(f"OCR failed: {e}")
                methods_tried.append("OCR (failed)")
        
        logger.error(f"All PDF extraction methods failed for {file_path}. Tried: {', '.join(methods_tried)}")
        return "", f"Failed: {', '.join(methods_tried)}"
    
    def extract_text_from_docx(self, file_path: str) -> Tuple[str, str]:
        """
        Extract text from DOCX using multiple methods
        Returns: (text, method_used)
        """
        methods_tried = []
        
        # Method 1: docx2txt (better for complex formatting)
        try:
            import docx2txt
            text = docx2txt.process(file_path)
            
            if text and len(text.strip()) >= self.min_text_length:
                return text.strip(), "docx2txt"
            methods_tried.append("docx2txt")
        except Exception as e:
            logger.debug(f"docx2txt failed: {e}")
            methods_tried.append("docx2txt (failed)")
        
        # Method 2: python-docx (fallback)
        try:
            doc = Document(file_path)
            text = ""
            
            # Extract paragraphs
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text += paragraph.text + "\n"
            
            # Extract tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        text += " | ".join(row_text) + "\n"
            
            # Extract headers and footers
            for section in doc.sections:
                if section.header:
                    for paragraph in section.header.paragraphs:
                        if paragraph.text.strip():
                            text += paragraph.text + "\n"
                
                if section.footer:
                    for paragraph in section.footer.paragraphs:
                        if paragraph.text.strip():
                            text += paragraph.text + "\n"
            
            if len(text.strip()) >= self.min_text_length:
                return text.strip(), "python-docx"
            methods_tried.append("python-docx")
        except Exception as e:
            logger.debug(f"python-docx failed: {e}")
            methods_tried.append("python-docx (failed)")
        
        # Method 3: Convert to PDF and use PDF extraction
        try:
            # This requires LibreOffice or similar converter
            temp_pdf = self._convert_docx_to_pdf(file_path)
            if temp_pdf:
                text, method = self.extract_text_from_pdf(temp_pdf)
                os.unlink(temp_pdf)  # Clean up temp file
                
                if len(text.strip()) >= self.min_text_length:
                    return text.strip(), f"docx->pdf->{method}"
                methods_tried.append("docx->pdf")
        except Exception as e:
            logger.debug(f"DOCX to PDF conversion failed: {e}")
            methods_tried.append("docx->pdf (failed)")
        
        logger.error(f"All DOCX extraction methods failed for {file_path}. Tried: {', '.join(methods_tried)}")
        return "", f"Failed: {', '.join(methods_tried)}"
    
    def _convert_docx_to_pdf(self, docx_path: str) -> Optional[str]:
        """Convert DOCX to PDF using LibreOffice (if available)"""
        try:
            # Check if LibreOffice is available
            result = subprocess.run(['libreoffice', '--version'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode != 0:
                return None
            
            # Create temp directory
            with tempfile.TemporaryDirectory() as temp_dir:
                # Convert DOCX to PDF
                cmd = [
                    'libreoffice', 
                    '--headless', 
                    '--convert-to', 'pdf',
                    '--outdir', temp_dir,
                    docx_path
                ]
                
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                
                if result.returncode == 0:
                    # Find the generated PDF
                    pdf_name = Path(docx_path).stem + '.pdf'
                    pdf_path = Path(temp_dir) / pdf_name
                    
                    if pdf_path.exists():
                        # Copy to a new temp file
                        temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
                        temp_pdf.close()
                        
                        import shutil
                        shutil.copy2(str(pdf_path), temp_pdf.name)
                        return temp_pdf.name
            
        except Exception as e:
            logger.debug(f"LibreOffice conversion failed: {e}")
        
        return None
    
    def extract_text(self, file_path: str) -> Tuple[str, str, str]:
        """
        Main extraction method
        Returns: (text, method_used, file_type)
        """
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        
        if extension == '.pdf':
            text, method = self.extract_text_from_pdf(str(file_path))
            return text, method, 'PDF'
        
        elif extension in ['.docx', '.doc']:
            text, method = self.extract_text_from_docx(str(file_path))
            return text, method, 'DOCX'
        
        elif extension == '.txt':
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                if len(text.strip()) >= self.min_text_length:
                    return text.strip(), "direct_read", 'TXT'
                else:
                    return "", "file_too_short", 'TXT'
            except Exception as e:
                return "", f"read_failed: {e}", 'TXT'
        
        else:
            return "", f"unsupported_format: {extension}", 'UNKNOWN'

# Improved CV Parser with better error handling
class ImprovedCVParser:
    """Enhanced CV parser with better text extraction and rate limiting"""
    
    def __init__(self, groq_api_key: str, model_name: str = "moonshotai/kimi-k2-instruct-0905"):
        from langchain_groq import ChatGroq
        from cv_rag_system import CandidateData  # Import from your main module
        
        self.llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name=model_name,
            temperature=0.1
        )
        self.structured_llm = self.llm.with_structured_output(CandidateData)
        self.text_extractor = ImprovedTextExtractor()
        self.last_request_time = 0
        self.min_request_interval = 1.0  # Minimum 1 second between requests
    
    def _rate_limit(self):
        """Simple rate limiting"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            logger.debug(f"Rate limiting: sleeping for {sleep_time:.2f} seconds")
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    def parse_cv_with_validation(self, file_path: str) -> Tuple[Optional[object], Dict[str, str]]:
        """
        Parse CV with comprehensive validation and error reporting
        Returns: (CandidateProfile or None, metadata dict)
        """
        from cv_rag_system import CandidateProfile  # Import from your main module
        from langchain_core.messages import SystemMessage, HumanMessage
        
        metadata = {
            'file_path': file_path,
            'file_name': Path(file_path).name,
            'file_size_mb': Path(file_path).stat().st_size / (1024 * 1024),
            'status': 'processing'
        }
        
        try:
            # Step 1: Extract text
            logger.info(f"Extracting text from: {metadata['file_name']}")
            text, extraction_method, file_type = self.text_extractor.extract_text(file_path)
            
            metadata.update({
                'extraction_method': extraction_method,
                'file_type': file_type,
                'text_length': len(text),
                'has_text': bool(text.strip())
            })
            
            if not text.strip():
                metadata['status'] = 'failed'
                metadata['error'] = f"No text extracted using {extraction_method}"
                logger.error(f"No text extracted from {metadata['file_name']} using {extraction_method}")
                return None, metadata
            
            # Step 2: Validate text quality
            if len(text.strip()) < 50:
                metadata['status'] = 'failed'
                metadata['error'] = f"Text too short ({len(text)} chars) - likely extraction issue"
                logger.error(f"Text too short for {metadata['file_name']}: {len(text)} characters")
                return None, metadata
            
            # Step 3: Rate limiting
            self._rate_limit()
            
            # Step 4: LLM parsing with retry logic
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    logger.info(f"Parsing with LLM (attempt {attempt + 1}/{max_retries}): {metadata['file_name']}")
                    
                    system_prompt = """You are an expert CV parser. Extract structured information from the CV text provided.

Guidelines for extraction:
- If any required field is missing, make reasonable assumptions or use appropriate defaults
- Normalize skills (e.g., "React.js" -> "React", "ML" -> "Machine Learning")  
- Calculate total experience from all positions mentioned
- Keep project descriptions concise but informative (1-2 sentences each)
- For missing contact info, use empty strings
- For companies, calculate tenure in years (round to nearest year)
- If the text seems incomplete, extract what you can and note limitations in the summary"""

                    human_prompt = f"""Parse the following CV/Resume and extract structured information:

File: {metadata['file_name']}
Text length: {len(text)} characters
Extraction method: {extraction_method}

CV Text:
{text[:8000]}  # Limit text to avoid token limits

Extract all available information according to the structured format."""
                    
                    messages = [
                        SystemMessage(content=system_prompt),
                        HumanMessage(content=human_prompt)
                    ]
                    
                    response = self.structured_llm.invoke(messages)
                    
                    # Convert companies from Pydantic models to dicts
                    companies_dict = [
                        {"name": comp.name, "tenure": comp.tenure, "role": comp.role}
                        for comp in response.companies
                    ]
                    
                    # Create CandidateProfile
                    profile = CandidateProfile(
                        candidate_id=str(__import__('uuid').uuid4()),
                        name=response.name if response.name else f"Unknown_{Path(file_path).stem}",
                        skills=response.skills,
                        projects=response.projects,
                        years_experience=response.years_experience,
                        companies=companies_dict,
                        certifications=response.certifications,
                        education=response.education,
                        location=response.location,
                        email=response.email,
                        phone=response.phone,
                        summary=response.summary
                    )
                    
                    metadata.update({
                        'status': 'success',
                        'candidate_name': profile.name,
                        'skills_count': len(profile.skills),
                        'projects_count': len(profile.projects),
                        'years_experience': profile.years_experience,
                        'llm_attempts': attempt + 1
                    })
                    
                    logger.info(f"Successfully parsed: {profile.name} from {metadata['file_name']}")
                    return profile, metadata
                    
                except Exception as e:
                    logger.warning(f"LLM parsing attempt {attempt + 1} failed for {metadata['file_name']}: {e}")
                    metadata[f'llm_error_attempt_{attempt + 1}'] = str(e)
                    
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt  # Exponential backoff
                        logger.info(f"Retrying in {wait_time} seconds...")
                        time.sleep(wait_time)
                    
            # All attempts failed
            metadata['status'] = 'failed'
            metadata['error'] = f"LLM parsing failed after {max_retries} attempts"
            logger.error(f"All LLM parsing attempts failed for {metadata['file_name']}")
            return None, metadata
            
        except Exception as e:
            metadata['status'] = 'failed'
            metadata['error'] = f"Unexpected error: {str(e)}"
            logger.error(f"Unexpected error processing {metadata['file_name']}: {e}")
            return None, metadata

# Usage example
def test_improved_parser():
    """Test the improved parser on problematic files"""
    
    # Initialize with your Groq API key
    groq_api_key = os.getenv("GROQ_API_KEY")
    parser = ImprovedCVParser(groq_api_key)
    
    # Test on a few files
    test_files = [
        "cv/ATS office manager cover letter.docx",
        "cv/Attorney resume.docx", 
        "cv/Color block resume.docx"
    ]
    
    for file_path in test_files:
        if os.path.exists(file_path):
            print(f"\n{'='*50}")
            print(f"Testing: {file_path}")
            print('='*50)
            
            profile, metadata = parser.parse_cv_with_validation(file_path)
            
            print(f"Status: {metadata['status']}")
            print(f"File type: {metadata.get('file_type', 'Unknown')}")
            print(f"Extraction method: {metadata.get('extraction_method', 'Unknown')}")
            print(f"Text length: {metadata.get('text_length', 0)} characters")
            
            if profile:
                print(f"✅ SUCCESS: Parsed {profile.name}")
                print(f"   Skills: {len(profile.skills)} found")
                print(f"   Experience: {profile.years_experience} years")
            else:
                print(f"❌ FAILED: {metadata.get('error', 'Unknown error')}")

if __name__ == "__main__":
    test_improved_parser()