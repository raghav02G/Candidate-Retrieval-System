import os
import sys
from pathlib import Path
import time
import json
from datetime import datetime
import logging
from typing import List, Dict, Tuple

sys.path.append(str(Path(__file__).parent))

from parsers.cv_parser import ImprovedCVParser
from retrieval.qdrant_store import QdrantVectorStore
# from config import Config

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

class RobustCVUploader:
    """Enhanced CV uploader with comprehensive error handling and recovery"""
    
    def __init__(self, groq_api_key: str, qdrant_url: str = "http://localhost:6333", model_name: str = "mixtral-8x7b-32768"):
        self.parser = ImprovedCVParser(groq_api_key, model_name)
        self.vector_store = QdrantVectorStore(qdrant_url)
        self.results = {
            'successful': [],
            'failed': [],
            'skipped': [],
            'metadata': []
        }
        self.supported_extensions = {'.pdf', '.docx', '.doc', '.txt'}
    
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
        
        logger.info(f"Folder analysis complete: {len(analysis['cv_files'])} CV files found")
        return analysis
    
    def process_single_cv_robust(self, cv_file: Path) -> Tuple[bool, Dict]:
        """Process single CV with comprehensive error handling and diagnostics"""
        
        try:
            # Parse CV with detailed metadata
            profile, metadata = self.parser.parse_cv_with_validation(str(cv_file))
            
            if profile is None:
                return False, metadata
            
            # Validate profile quality
            quality_score = self._assess_profile_quality(profile, metadata)
            metadata['quality_score'] = quality_score
            
            if quality_score < 0.3:  # Low quality threshold
                metadata['status'] = 'skipped'
                metadata['error'] = f"Low quality profile (score: {quality_score:.2f})"
                logger.warning(f"Skipping low quality profile: {cv_file.name} (score: {quality_score:.2f})")
                return False, metadata
            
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
            return False, metadata
    
    def _assess_profile_quality(self, profile, metadata: Dict) -> float:
        """Assess the quality of extracted profile data"""
        score = 0.0
        max_score = 10.0
        
        # Basic info completeness (3 points)
        if profile.name and profile.name.strip() and profile.name != f"Unknown_{Path(metadata['file_path']).stem}":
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
    