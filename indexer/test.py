#!/usr/bin/env python3
"""
Updated Robust CV Uploader
Enhanced version that handles problematic files and provides detailed diagnostics
Compatible with your current system structure
"""

import os
import sys
from pathlib import Path
import time
import json
from datetime import datetime
import logging
from typing import List, Dict, Tuple, Optional
import traceback

# Enhanced text extraction libraries
try:
    import docx2txt
    HAS_DOCX2TXT = True
except ImportError:
    HAS_DOCX2TXT = False

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

# Standard libraries
import PyPDF2
from docx import Document
from pydantic import BaseModel, Field

# Add the main module to path
# sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))

# Import your existing modules
try:
    from parsers.cv_parser import ImprovedCVParser
    from retrieval.qdrant_store import QdrantVectorStore
    from models.candidate_profile import CandidateProfile
    from config import Config
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure your modules are in the correct paths")
    sys.exit(1)

# Configure detailed logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('robust_cv_upload.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class EnhancedTextExtractor:
    """Enhanced text extraction with multiple fallback methods"""
    
    def __init__(self):
        self.min_text_length = 100  # Minimum text length to consider valid
        
    def extract_text_from_pdf(self, file_path: str) -> Tuple[str, str]:
        """Extract text from PDF using multiple methods"""
        methods_tried = []
        
        # Method 1: pdfplumber (if available)
        if HAS_PDFPLUMBER:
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
        
        logger.error(f"All PDF extraction methods failed for {file_path}. Tried: {', '.join(methods_tried)}")
        return "", f"Failed: {', '.join(methods_tried)}"
    
    def extract_text_from_docx(self, file_path: str) -> Tuple[str, str]:
        """Extract text from DOCX using multiple methods"""
        methods_tried = []
        
        # Method 1: docx2txt (if available)
        if HAS_DOCX2TXT:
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
            
            if len(text.strip()) >= self.min_text_length:
                return text.strip(), "python-docx"
            methods_tried.append("python-docx")
        except Exception as e:
            logger.debug(f"python-docx failed: {e}")
            methods_tried.append("python-docx (failed)")
        
        logger.error(f"All DOCX extraction methods failed for {file_path}. Tried: {', '.join(methods_tried)}")
        return "", f"Failed: {', '.join(methods_tried)}"
    
    def extract_text(self, file_path: str) -> Tuple[str, str, str]:
        """Main extraction method"""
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

class RobustCVUploader:
    """Enhanced CV uploader with comprehensive error handling and recovery"""
    
    def __init__(self, groq_api_key: str, qdrant_url: str = "http://localhost:6333", model_name: str = "moonshotai/kimi-k2-instruct-0905"):
        try:
            # Initialize text extractor
            self.text_extractor = EnhancedTextExtractor()
            
            # Initialize vector store
            self.vector_store = QdrantVectorStore(qdrant_url)
            
            # Initialize parser (create a simple one if ImprovedCVParser is not available)
            try:
                self.parser = ImprovedCVParser(groq_api_key, model_name)
                self.has_improved_parser = True
            except:
                # Fallback to basic parsing if ImprovedCVParser is not available
                self.groq_api_key = groq_api_key
                self.model_name = model_name
                self.has_improved_parser = False
                logger.warning("Using basic parser as fallback")
            
            self.results = {
                'successful': [],
                'failed': [],
                'skipped': [],
                'metadata': []
            }
            self.supported_extensions = {'.pdf', '.docx', '.doc', '.txt'}
            self.last_request_time = 0
            self.min_request_interval = 1.0
            
        except Exception as e:
            logger.error(f"Failed to initialize RobustCVUploader: {e}")
            raise
    
    def _rate_limit(self):
        """Simple rate limiting"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            logger.debug(f"Rate limiting: sleeping for {sleep_time:.2f} seconds")
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    def analyze_folder(self, folder_path: str) -> Dict:
        """Analyze folder contents and provide diagnostics"""
        folder = Path(folder_path)
        
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")
        
        analysis = {
            'folder_path': str(folder),
            'total_files': 0,
            'cv_files': [],
            'by_extension': {},
            'by_size': {'small': 0, 'medium': 0, 'large': 0, 'too_large': 0},
            'issues': []
        }
        
        # Find all files
        all_files = list(folder.glob("*"))
        analysis['total_files'] = len(all_files)
        
        # Analyze CV files
        for file in all_files:
            if file.is_file() and file.suffix.lower() in self.supported_extensions:
                try:
                    size_mb = file.stat().st_size / (1024 * 1024)
                    
                    cv_info = {
                        'name': file.name,
                        'path': str(file),
                        'extension': file.suffix.lower(),
                        'size_mb': round(size_mb, 2)
                    }
                    
                    # Size categorization
                    if size_mb > 10:
                        analysis['by_size']['too_large'] += 1
                        cv_info['issue'] = 'File too large (>10MB)'
                        analysis['issues'].append(f"{file.name}: File too large ({size_mb:.1f}MB)")
                    elif size_mb > 1:
                        analysis['by_size']['large'] += 1
                    elif size_mb > 0.1:
                        analysis['by_size']['medium'] += 1
                    else:
                        analysis['by_size']['small'] += 1
                        if size_mb < 0.01:  # Less than 10KB
                            cv_info['issue'] = 'File very small (<10KB)'
                            analysis['issues'].append(f"{file.name}: Very small file ({size_mb*1024:.0f}KB)")
                    
                    analysis['cv_files'].append(cv_info)
                    
                    # Count by extension
                    ext = file.suffix.lower()
                    analysis['by_extension'][ext] = analysis['by_extension'].get(ext, 0) + 1
                    
                except Exception as e:
                    logger.warning(f"Error analyzing file {file.name}: {e}")
                    analysis['issues'].append(f"{file.name}: Error analyzing file")
        
        logger.info(f"Folder analysis complete: {len(analysis['cv_files'])} CV files found")
        return analysis
    
    def parse_cv_basic(self, file_path: str) -> Tuple[Optional[CandidateProfile], Dict]:
        """Basic CV parsing fallback method"""
        metadata = {
            'file_path': file_path,
            'file_name': Path(file_path).name,
            'file_size_mb': Path(file_path).stat().st_size / (1024 * 1024),
            'status': 'processing'
        }
        
        try:
            # Extract text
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
                return None, metadata
            
            if len(text.strip()) < 50:
                metadata['status'] = 'failed'
                metadata['error'] = f"Text too short ({len(text)} chars)"
                return None, metadata
            
            # Create a basic profile from extracted text
            import uuid
            profile = CandidateProfile(
                candidate_id=str(uuid.uuid4()),
                name=f"Candidate_{Path(file_path).stem}",
                skills=[],
                projects=[],
                years_experience=0,
                companies=[],
                certifications=[],
                education="",
                location="",
                email="",
                phone="",
                summary=text[:200] + "..." if len(text) > 200 else text
            )
            
            metadata['status'] = 'success'
            metadata['candidate_name'] = profile.name
            
            return profile, metadata
            
        except Exception as e:
            metadata['status'] = 'failed'
            metadata['error'] = f"Basic parsing error: {str(e)}"
            return None, metadata
    
    def process_single_cv_robust(self, cv_file: Path) -> Tuple[bool, Dict]:
        """Process single CV with comprehensive error handling and diagnostics"""
        
        try:
            # Rate limiting
            self._rate_limit()
            
            # Parse CV with detailed metadata
            if self.has_improved_parser:
                profile, metadata = self.parser.parse_cv_with_validation(str(cv_file))
            else:
                profile, metadata = self.parse_cv_basic(str(cv_file))
            
            if profile is None:
                return False, metadata
            

            # Validate profile quality
            # quality_score = self._assess_profile_quality(profile, metadata)
            # metadata['quality_score'] = quality_score
            
            # if quality_score < 0.2:  # Lower threshold for basic parser
            #     metadata['status'] = 'skipped'
            #     metadata['error'] = f"Low quality profile (score: {quality_score:.2f})"
            #     logger.warning(f"Skipping low quality profile: {cv_file.name} (score: {quality_score:.2f})")
            #     return False, metadata
            
            # Store in vector database
            success = self.vector_store.add_candidate(profile)
            
            if success:
                metadata['status'] = 'success'
                metadata['vector_stored'] = True
                logger.info(f"✅ Successfully processed and stored: {profile.name}")
                return True, metadata
            else:
                metadata['status'] = 'failed'
                metadata['error'] = 'Failed to store in vector database'
                metadata['vector_stored'] = False
                logger.error(f"Failed to store in vector DB: {cv_file.name}")
                return False, metadata
                
        except Exception as e:
            metadata = {
                'file_path': str(cv_file),
                'file_name': cv_file.name,
                'status': 'failed',
                'error': f"Unexpected error: {str(e)}",
                'file_size_mb': cv_file.stat().st_size / (1024 * 1024)
            }
            logger.error(f"Unexpected error processing {cv_file.name}: {e}")
            logger.error(traceback.format_exc())
            return False, metadata
    
    def _assess_profile_quality(self, profile, metadata: Dict) -> float:
        """Assess the quality of extracted profile data"""
        score = 0.0
        max_score = 10.0
        
        # Basic info completeness (3 points)
        if profile.name and profile.name.strip() and "Unknown_" not in profile.name:
            score += 1.0
        if profile.email and '@' in profile.email:
            score += 1.0
        if profile.phone and len(profile.phone.strip()) >= 10:
            score += 1.0
        
        # Skills (2 points)
        if len(profile.skills) >= 3:
            score += 1.0
        if len(profile.skills) >= 6:
            score += 1.0
        
        # Experience (2 points)
        if profile.years_experience > 0:
            score += 1.0
        if len(profile.companies) > 0:
            score += 1.0
        
        # Projects and details (2 points)
        if len(profile.projects) > 0:
            score += 1.0
        if profile.summary and len(profile.summary) >= 50:
            score += 1.0
        
        # Text quality bonus (1 point)
        if metadata.get('text_length', 0) >= 500:
            score += 1.0
        
        return score / max_score
    
    def upload_with_recovery(
        self,
        folder_path: str,
        skip_failed: bool = True,
        detailed_report: bool = True,
        max_retries: int = 2
    ) -> Dict:
        """Upload CVs with recovery mechanisms and detailed reporting"""
        
        print(f"\n{'='*60}")
        print(f"🚀 ROBUST CV UPLOAD STARTED")
        print(f"{'='*60}")
        
        start_time = time.time()
        
        # Step 1: Analyze folder
        print("🔍 Analyzing folder contents...")
        try:
            analysis = self.analyze_folder(folder_path)
        except Exception as e:
            logger.error(f"Folder analysis failed: {e}")
            return {'error': f"Folder analysis failed: {e}"}
        
        # Display analysis
        print(f"\n📊 FOLDER ANALYSIS")
        print(f"📁 Folder: {analysis['folder_path']}")
        print(f"📄 Total files: {analysis['total_files']}")
        print(f"📋 CV files found: {len(analysis['cv_files'])}")
        print(f"📏 File sizes - Small: {analysis['by_size']['small']}, Medium: {analysis['by_size']['medium']}, Large: {analysis['by_size']['large']}")
        
        if analysis['by_size']['too_large'] > 0:
            print(f"⚠️  Files too large (>10MB): {analysis['by_size']['too_large']}")
        
        if analysis['issues']:
            print(f"⚠️  Issues found: {len(analysis['issues'])}")
            for issue in analysis['issues'][:5]:  # Show first 5
                print(f"   • {issue}")
            if len(analysis['issues']) > 5:
                print(f"   ... and {len(analysis['issues']) - 5} more issues")
        
        print(f"\n📝 File types:")
        for ext, count in analysis['by_extension'].items():
            print(f"   {ext}: {count} files")
        
        if not analysis['cv_files']:
            print("❌ No processable CV files found!")
            return analysis
        
        # Step 2: Confirm processing
        processable_files = [f for f in analysis['cv_files'] if f.get('issue') != 'File too large (>10MB)']
        
        confirm = input(f"\n🚀 Process {len(processable_files)} CV files? (y/n): ").lower().strip()
        if confirm != 'y':
            print("❌ Upload cancelled by user")
            return analysis
        
        # Step 3: Process files
        print(f"\n🔄 Processing {len(processable_files)} CV files...")
        print("-" * 60)
        
        for i, cv_info in enumerate(processable_files, 1):
            cv_file = Path(cv_info['path'])
            
            print(f"[{i}/{len(processable_files)}] {cv_file.name[:45]:<45} ", end="")
            
            # Skip files that are too large
            if cv_info.get('issue') == 'File too large (>10MB)':
                print("🟡 SKIP (too large)")
                self.results['skipped'].append({
                    'file': str(cv_file),
                    'filename': cv_file.name,
                    'reason': 'File too large (>10MB)'
                })
                continue
            
            # Process with retries
            success = False
            final_metadata = None
            
            for attempt in range(max_retries):
                try:
                    success, metadata = self.process_single_cv_robust(cv_file)
                    final_metadata = metadata
                    
                    if success:
                        break
                    elif attempt < max_retries - 1:
                        print(f"⏳ Retry {attempt + 2}/{max_retries}... ", end="")
                        time.sleep(2)
                        
                except Exception as e:
                    final_metadata = {
                        'file_path': str(cv_file),
                        'file_name': cv_file.name,
                        'status': 'failed',
                        'error': f"Exception on attempt {attempt + 1}: {str(e)}"
                    }
                    if attempt < max_retries - 1:
                        print(f"⏳ Retry {attempt + 2}/{max_retries}... ", end="")
                        time.sleep(3)
            
            # Record results
            if success:
                print("✅ SUCCESS")
                self.results['successful'].append({
                    'file': str(cv_file),
                    'filename': cv_file.name,
                    'candidate_name': final_metadata.get('candidate_name', 'Unknown'),
                    'quality_score': final_metadata.get('quality_score', 0),
                    'method': final_metadata.get('extraction_method', 'Unknown')
                })
            else:
                status = final_metadata.get('status', 'failed')
                error = final_metadata.get('error', 'Unknown error')
                
                if status == 'skipped':
                    print(f"🟡 SKIP ({error[:30]})")
                    self.results['skipped'].append({
                        'file': str(cv_file),
                        'filename': cv_file.name,
                        'reason': error
                    })
                else:
                    print(f"❌ FAIL ({error[:30]})")
                    self.results['failed'].append({
                        'file': str(cv_file),
                        'filename': cv_file.name,
                        'error': error
                    })
            
            # Store detailed metadata
            if final_metadata:
                self.results['metadata'].append(final_metadata)
        
        # Step 4: Generate report
        end_time = time.time()
        processing_time = end_time - start_time
        
        report = self._generate_detailed_report(analysis, processing_time)
        
        if detailed_report:
            self._save_detailed_report(report)
        
        self._print_summary(report)
        
        return report
    
    def _generate_detailed_report(self, folder_analysis: Dict, processing_time: float) -> Dict:
        """Generate comprehensive processing report"""
        
        successful = len(self.results['successful'])
        failed = len(self.results['failed'])
        skipped = len(self.results['skipped'])
        total_attempted = successful + failed + skipped
        
        # Analyze failure reasons
        failure_reasons = {}
        extraction_methods = {}
        quality_scores = []
        
        for metadata in self.results['metadata']:
            # Failure reasons
            if metadata.get('status') == 'failed':
                error = metadata.get('error', 'Unknown')
                if 'No text extracted' in error:
                    reason = 'Text extraction failed'
                elif 'Text too short' in error:
                    reason = 'Insufficient text'
                elif 'LLM parsing failed' in error:
                    reason = 'LLM parsing failed'
                elif 'rate limit' in error.lower():
                    reason = 'API rate limit'
                else:
                    reason = 'Other error'
                
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            
            # Extraction methods
            method = metadata.get('extraction_method', 'Unknown')
            extraction_methods[method] = extraction_methods.get(method, 0) + 1
            
            # Quality scores
            if metadata.get('quality_score') is not None:
                quality_scores.append(metadata['quality_score'])
        
        report = {
            'summary': {
                'folder_path': folder_analysis['folder_path'],
                'timestamp': datetime.now().isoformat(),
                'processing_time_seconds': round(processing_time, 2),
                'total_files_found': len(folder_analysis['cv_files']),
                'total_attempted': total_attempted,
                'successful': successful,
                'failed': failed,
                'skipped': skipped,
                'success_rate': round((successful / max(1, total_attempted)) * 100, 1),
                'avg_quality_score': round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0
            },
            'folder_analysis': folder_analysis,
            'failure_analysis': {
                'by_reason': failure_reasons,
                'by_extraction_method': extraction_methods,
                'common_issues': self._identify_common_issues()
            },
            'results': self.results,
            'recommendations': self._generate_recommendations(failure_reasons, extraction_methods)
        }
        
        return report
    
    def _identify_common_issues(self) -> List[str]:
        """Identify common patterns in failures"""
        issues = []
        
        # Check for extraction method failures
        extraction_failures = 0
        for metadata in self.results['metadata']:
            if 'No text extracted' in metadata.get('error', ''):
                extraction_failures += 1
        
        if extraction_failures > 3:
            issues.append(f"{extraction_failures} files failed text extraction - may need OCR or format conversion")
        
        # Check for rate limiting
        rate_limit_issues = sum(1 for m in self.results['metadata'] if 'rate limit' in m.get('error', '').lower())
        if rate_limit_issues > 0:
            issues.append(f"{rate_limit_issues} files hit API rate limits - consider slower processing")
        
        # Check for file format issues
        docx_failures = sum(1 for m in self.results['metadata'] 
                          if m.get('file_name', '').endswith('.docx') and m.get('status') == 'failed')
        if docx_failures > 2:
            issues.append(f"{docx_failures} DOCX files failed - may have complex formatting or be corrupted")
        
        return issues
    
    def _generate_recommendations(self, failure_reasons: Dict, extraction_methods: Dict) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        if failure_reasons.get('Text extraction failed', 0) > 2:
            recommendations.append("Install enhanced libraries: pip install docx2txt pdfplumber")
            if not HAS_DOCX2TXT:
                recommendations.append("Missing docx2txt - install for better DOCX processing")
            if not HAS_PDFPLUMBER:
                recommendations.append("Missing pdfplumber - install for better PDF processing")
        
        if failure_reasons.get('API rate limit', 0) > 0:
            recommendations.append("Increase delays between API calls (currently 1 second)")
        
        if failure_reasons.get('LLM parsing failed', 0) > 2:
            recommendations.append("Try using a different Groq model (e.g., llama2-70b-4096)")
        
        if extraction_methods.get('Failed', 0) > 3:
            recommendations.append("Check file permissions and available disk space")
        
        return recommendations
    
    def _print_summary(self, report: Dict):
        """Print comprehensive summary"""
        summary = report['summary']
        failure_analysis = report['failure_analysis']
        
        print(f"\n{'='*60}")
        print(f"📊 DETAILED UPLOAD SUMMARY")
        print(f"{'='*60}")
        print(f"✅ Successful: {summary['successful']}")
        print(f"❌ Failed: {summary['failed']}")
        print(f"🟡 Skipped: {summary['skipped']}")
        print(f"📊 Total processed: {summary['total_attempted']}")
        print(f"🎯 Success rate: {summary['success_rate']}%")
        print(f"⏱️  Processing time: {summary['processing_time_seconds']} seconds")
        print(f"📈 Average quality score: {summary['avg_quality_score']:.2f}")
        print(f"{'='*60}")
        
        # Show successful candidates
        if self.results['successful']:
            print(f"\n✅ Successfully processed candidates:")
            for i, success in enumerate(self.results['successful'][:10], 1):
                name = success.get('candidate_name', 'Unknown')
                quality = success.get('quality_score', 0)
                method = success.get('method', 'Unknown')
                print(f"   {i}. {name} (Q: {quality:.2f}, {method})")
            
            if len(self.results['successful']) > 10:
                print(f"   ... and {len(self.results['successful']) - 10} more")
        
        # Show failure analysis
        if failure_analysis['by_reason']:
            print(f"\n❌ Failure analysis:")
            for reason, count in failure_analysis['by_reason'].items():
                print(f"   • {reason}: {count} files")
        
        # Show recommendations
        if report['recommendations']:
            print(f"\n💡 Recommendations:")
            for rec in report['recommendations']:
                print(f"   • {rec}")
        
        # Show common issues
        if failure_analysis['common_issues']:
            print(f"\n⚠️  Common issues identified:")
            for issue in failure_analysis['common_issues']:
                print(f"   • {issue}")
    
    def _save_detailed_report(self, report: Dict):
        """Save detailed JSON report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = f"robust_cv_upload_report_{timestamp}.json"
        
        try:
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            print(f"📄 Detailed report saved: {report_file}")
        except Exception as e:
            logger.error(f"Failed to save report: {e}")

def main():
    """Main function with enhanced options"""
    print("🚀 Updated Robust CV Upload Utility")
    print("Enhanced with comprehensive error handling and diagnostics")
    print("=" * 60)
    
    # Check for optional libraries
    print("\n🔍 Checking optional libraries...")
    if HAS_DOCX2TXT:
        print("✅ docx2txt available - enhanced DOCX processing")
    else:
        print("⚠️  docx2txt not available - install for better DOCX processing")
        print("   pip install docx2txt")
    
    if HAS_PDFPLUMBER:
        print("✅ pdfplumber available - enhanced PDF processing")
    else:
        print("⚠️  pdfplumber not available - install for better PDF processing")
        print("   pip install pdfplumber")
    
    # Check configuration
    try:
        if hasattr(Config, 'GROQ_API_KEY') and Config.GROQ_API_KEY and Config.GROQ_API_KEY != "your-groq-api-key-here":
            api_key = Config.GROQ_API_KEY
            print("✅ Groq API key found in config")
        else:
            raise AttributeError("No valid API key in config")
    except:
        print("⚠️ WARNING: Please set your Groq API key")
        api_key = input("Enter your Groq API key: ").strip()
        if not api_key:
            print("❌ Groq API key required. Exiting.")
            return
    
    # Test connections
    try:
        from qdrant_client import QdrantClient
        qdrant_url = getattr(Config, 'QDRANT_URL', 'http://localhost:6333')
        client = QdrantClient(url=qdrant_url)
        client.get_collections()
        print("✅ Qdrant connection successful")
    except Exception as e:
        print(f"❌ Qdrant connection failed: {e}")
        print("Make sure Qdrant is running on localhost:6333")
        return
    
    # Get folder path
    default_folder = r"D:\cv_rag_system\cv"
    # folder_path = input(f"\nEnter CV folder path (default: {default_folder}): ").strip()
    folder_path = default_folder

    if not folder_path:
        folder_path = default_folder
    
    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        return
    
    # Configuration options
    print("\n📋 Upload Configuration:")
    detailed_report = input("Generate detailed report? (y/n, default: y): ").lower().strip() != 'n'
    max_retries = 2
    
    try:
        max_retries = int(input("Max retries per file (default: 2): ") or "2")
        max_retries = max(1, min(max_retries, 5))
    except ValueError:
        max_retries = 2
    
    # Get model name
    try:
        model_name = getattr(Config, 'GROQ_MODEL', 'moonshotai/kimi-k2-instruct-0905')
    except:
        model_name = 'moonshotai/kimi-k2-instruct-0905'
    
    print(f"Using model: {model_name}")
    
    # Initialize uploader
    try:
        qdrant_url = getattr(Config, 'QDRANT_URL', 'http://localhost:6333')
        uploader = RobustCVUploader(
            groq_api_key=api_key,
            qdrant_url=qdrant_url,
            model_name=model_name
        )
        print("✅ Uploader initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize uploader: {e}")
        print("Error details:", str(e))
        return
    
    # Start robust upload
    try:
        report = uploader.upload_with_recovery(
            folder_path=folder_path,
            detailed_report=detailed_report,
            max_retries=max_retries
        )
        
        print("\n🎉 Robust upload completed!")
        
        # Offer to show detailed results
        if report.get('results') and input("\nShow detailed results? (y/n): ").lower().strip() == 'y':
            print("\n📋 DETAILED RESULTS:")
            
            if report['results']['successful']:
                print(f"\n✅ Successful ({len(report['results']['successful'])}):")
                for success in report['results']['successful']:
                    quality = success.get('quality_score', 0)
                    method = success.get('method', 'Unknown')
                    print(f"   • {success['filename']} → {success['candidate_name']} (Q: {quality:.2f}, {method})")
            
            if report['results']['failed']:
                print(f"\n❌ Failed ({len(report['results']['failed'])}):")
                for failure in report['results']['failed']:
                    print(f"   • {failure['filename']}: {failure['error'][:80]}...")
            
            if report['results']['skipped']:
                print(f"\n🟡 Skipped ({len(report['results']['skipped'])}):")
                for skip in report['results']['skipped']:
                    print(f"   • {skip['filename']}: {skip['reason'][:80]}...")
        
        # Test search functionality if successful uploads
        if report.get('results', {}).get('successful'):
            test_search = input("\n🔍 Test search functionality with uploaded candidates? (y/n): ").lower().strip()
            if test_search == 'y':
                test_search_functionality(api_key, qdrant_url, model_name)
    
    except Exception as e:
        print(f"❌ Upload failed: {e}")
        print("Error details:", str(e))
        import traceback
        traceback.print_exc()

def test_search_functionality(groq_api_key: str, qdrant_url: str, model_name: str):
    """Test search functionality after successful upload"""
    print("\n🔍 Testing search functionality...")
    
    try:
        # Import your CV matcher
        from retrieval.cv_matcher import CVMatcher
        
        matcher = CVMatcher(
            groq_api_key=groq_api_key,
            qdrant_url=qdrant_url,
            model_name=model_name
        )
        
        # Test searches
        test_queries = [
            {
                "description": "Python developer with Django experience",
                "required_skills": ["Python"],
                "preferred_skills": ["Django", "REST API"],
                "min_experience": 0
            },
            {
                "description": "Software engineer with web development skills",
                "required_skills": ["JavaScript"],
                "preferred_skills": ["React", "Node.js"],
                "min_experience": 1
            },
            {
                "description": "Data scientist with machine learning experience",
                "required_skills": ["Machine Learning"],
                "preferred_skills": ["Python", "TensorFlow"],
                "min_experience": 0
            }
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n--- Test Query {i} ---")
            print(f"Description: {query['description']}")
            print(f"Required skills: {', '.join(query['required_skills'])}")
            
            try:
                candidates = matcher.find_best_candidates(
                    job_description=query["description"],
                    required_skills=query["required_skills"],
                    preferred_skills=query["preferred_skills"],
                    min_experience=query["min_experience"],
                    top_k=3
                )
                
                if candidates:
                    print(f"✅ Found {len(candidates)} candidates:")
                    for j, candidate in enumerate(candidates, 1):
                        name = candidate.get('name', 'Unknown')
                        experience = candidate.get('years_experience', 0)
                        skills = ', '.join(candidate.get('skills', [])[:3])
                        score = candidate.get('combined_score', 0)
                        print(f"   {j}. {name} - {experience}y exp - Skills: {skills} - Score: {score:.3f}")
                else:
                    print("⚠️  No matching candidates found")
                    
            except Exception as e:
                print(f"❌ Search failed: {e}")
        
        print("\n✅ Search functionality test completed!")
        
    except Exception as e:
        print(f"❌ Search test failed: {e}")
        print("Make sure your CV matcher is properly configured")

if __name__ == "__main__":
    main()