#!/usr/bin/env python3
"""
Batch CV Upload Utility
Process multiple CV files from a folder and upload them to the RAG system
"""

import os
import sys
from pathlib import Path
import time
from typing import List, Dict, Tuple
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from datetime import datetime

# Add the main module to path
sys.path.append(str(Path(__file__).parent))

from cv_rag_system import CVMatcher
from config import Config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cv_upload.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class BatchCVUploader:
    """Batch CV upload and processing utility"""
    
    def __init__(self, groq_api_key: str, qdrant_url: str = "http://localhost:6333", model_name: str = "mixtral-8x7b-32768"):
        self.matcher = CVMatcher(groq_api_key, qdrant_url, model_name)
        self.supported_extensions = {'.pdf', '.docx', '.doc', '.txt'}
        self.results = {
            'successful': [],
            'failed': [],
            'skipped': [],
            'total_processed': 0
        }
    
    def find_cv_files(self, folder_path: str, recursive: bool = False) -> List[Path]:
        """Find all CV files in the specified folder"""
        folder = Path(folder_path)
        
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")
        
        cv_files = []
        
        if recursive:
            # Search recursively in all subdirectories
            for ext in self.supported_extensions:
                cv_files.extend(folder.rglob(f"*{ext}"))
        else:
            # Search only in the specified folder
            for ext in self.supported_extensions:
                cv_files.extend(folder.glob(f"*{ext}"))
        
        logger.info(f"Found {len(cv_files)} CV files in {folder_path}")
        return sorted(cv_files)
    
    def process_single_cv(self, cv_file: Path) -> Tuple[str, bool, str]:
        """Process a single CV file"""
        try:
            logger.info(f"Processing: {cv_file.name}")
            
            # Check file size (skip if too large, e.g., > 10MB)
            file_size_mb = cv_file.stat().st_size / (1024 * 1024)
            if file_size_mb > 10:
                logger.warning(f"Skipping {cv_file.name} - file too large ({file_size_mb:.1f}MB)")
                return str(cv_file), False, f"File too large: {file_size_mb:.1f}MB"
            
            # Process the CV
            success = self.matcher.process_cv(str(cv_file))
            
            if success:
                logger.info(f"✅ Successfully processed: {cv_file.name}")
                return str(cv_file), True, "Success"
            else:
                logger.error(f"❌ Failed to process: {cv_file.name}")
                return str(cv_file), False, "Processing failed"
                
        except Exception as e:
            logger.error(f"❌ Error processing {cv_file.name}: {str(e)}")
            return str(cv_file), False, str(e)
    
    def process_batch_sequential(self, cv_files: List[Path], show_progress: bool = True) -> Dict:
        """Process CV files sequentially (safer, slower)"""
        total_files = len(cv_files)
        
        for i, cv_file in enumerate(cv_files, 1):
            if show_progress:
                print(f"\n[{i}/{total_files}] Processing: {cv_file.name}")
            
            file_path, success, message = self.process_single_cv(cv_file)
            
            if success:
                self.results['successful'].append({
                    'file': file_path,
                    'filename': cv_file.name,
                    'message': message
                })
            else:
                self.results['failed'].append({
                    'file': file_path,
                    'filename': cv_file.name,
                    'error': message
                })
            
            self.results['total_processed'] += 1
            
            # Small delay to avoid overwhelming the API
            time.sleep(0.5)
        
        return self.results
    
    def process_batch_parallel(self, cv_files: List[Path], max_workers: int = 3, show_progress: bool = True) -> Dict:
        """Process CV files in parallel (faster, but be careful with API limits)"""
        total_files = len(cv_files)
        
        print(f"\n🚀 Starting parallel processing with {max_workers} workers...")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_file = {
                executor.submit(self.process_single_cv, cv_file): cv_file 
                for cv_file in cv_files
            }
            
            # Process completed tasks
            for i, future in enumerate(as_completed(future_to_file), 1):
                cv_file = future_to_file[future]
                
                if show_progress:
                    print(f"[{i}/{total_files}] Completed: {cv_file.name}")
                
                try:
                    file_path, success, message = future.result()
                    
                    if success:
                        self.results['successful'].append({
                            'file': file_path,
                            'filename': cv_file.name,
                            'message': message
                        })
                    else:
                        self.results['failed'].append({
                            'file': file_path,
                            'filename': cv_file.name,
                            'error': message
                        })
                    
                    self.results['total_processed'] += 1
                    
                except Exception as e:
                    logger.error(f"Unexpected error processing {cv_file.name}: {e}")
                    self.results['failed'].append({
                        'file': str(cv_file),
                        'filename': cv_file.name,
                        'error': f"Unexpected error: {str(e)}"
                    })
        
        return self.results
    
    def upload_from_folder(
        self, 
        folder_path: str, 
        recursive: bool = False, 
        parallel: bool = False, 
        max_workers: int = 3,
        save_report: bool = True
    ) -> Dict:
        """Main function to upload all CVs from a folder"""
        
        print(f"\n{'='*60}")
        print(f"🔄 BATCH CV UPLOAD STARTED")
        print(f"{'='*60}")
        print(f"📁 Folder: {folder_path}")
        print(f"🔄 Recursive: {recursive}")
        print(f"⚡ Parallel: {parallel} (workers: {max_workers})" if parallel else "🔄 Sequential processing")
        print(f"{'='*60}")
        
        start_time = time.time()
        
        try:
            # Find all CV files
            cv_files = self.find_cv_files(folder_path, recursive)
            
            if not cv_files:
                print("❌ No CV files found in the specified folder!")
                return self.results
            
            print(f"\n📊 Found {len(cv_files)} CV files:")
            for i, cv_file in enumerate(cv_files[:10], 1):  # Show first 10
                print(f"   {i}. {cv_file.name}")
            if len(cv_files) > 10:
                print(f"   ... and {len(cv_files) - 10} more files")
            
            # Confirm before processing
            confirm = input(f"\n🚀 Process {len(cv_files)} CV files? (y/n): ").lower().strip()
            if confirm != 'y':
                print("❌ Upload cancelled by user")
                return self.results
            
            # Process files
            if parallel:
                results = self.process_batch_parallel(cv_files, max_workers)
            else:
                results = self.process_batch_sequential(cv_files)
            
            # Calculate processing time
            end_time = time.time()
            processing_time = end_time - start_time
            
            # Print summary
            self.print_summary(processing_time)
            
            # Save report
            if save_report:
                self.save_report(folder_path, processing_time)
            
            return results
            
        except Exception as e:
            logger.error(f"Batch upload failed: {e}")
            print(f"❌ Batch upload failed: {e}")
            return self.results
    
    def print_summary(self, processing_time: float):
        """Print processing summary"""
        successful = len(self.results['successful'])
        failed = len(self.results['failed'])
        total = self.results['total_processed']
        
        print(f"\n{'='*60}")
        print(f"📊 BATCH UPLOAD SUMMARY")
        print(f"{'='*60}")
        print(f"✅ Successful: {successful}")
        print(f"❌ Failed: {failed}")
        print(f"📊 Total processed: {total}")
        print(f"⏱️  Processing time: {processing_time:.1f} seconds")
        print(f"⚡ Average time per CV: {processing_time/max(1, total):.1f} seconds")
        print(f"🎯 Success rate: {(successful/max(1, total)*100):.1f}%")
        print(f"{'='*60}")
        
        # Show failed files if any
        if failed > 0:
            print(f"\n❌ Failed files:")
            for fail in self.results['failed'][:10]:  # Show first 10 failures
                print(f"   • {fail['filename']}: {fail['error']}")
            if failed > 10:
                print(f"   ... and {failed - 10} more failures")
    
    def save_report(self, folder_path: str, processing_time: float):
        """Save detailed processing report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = f"cv_upload_report_{timestamp}.json"
        
        report = {
            'upload_details': {
                'folder_path': folder_path,
                'timestamp': datetime.now().isoformat(),
                'processing_time_seconds': processing_time,
                'total_files': self.results['total_processed'],
                'successful_count': len(self.results['successful']),
                'failed_count': len(self.results['failed'])
            },
            'results': self.results
        }
        
        try:
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"📄 Detailed report saved: {report_file}")
        except Exception as e:
            logger.error(f"Failed to save report: {e}")

def main():
    """Main function for command-line usage"""
    print("🚀 Batch CV Upload Utility")
    print("=" * 40)
    
    # Check configuration
    if Config.GROQ_API_KEY == "your-groq-api-key-here":
        print("⚠️ WARNING: Please set your Groq API key")
        api_key = input("Enter your Groq API key: ").strip()
        if not api_key:
            print("❌ Groq API key required. Exiting.")
            return
    else:
        api_key = Config.GROQ_API_KEY
    
    # Test connections
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=Config.QDRANT_URL)
        client.get_collections()
        print("✅ Qdrant connection successful")
    except Exception as e:
        print(f"❌ Qdrant connection failed: {e}")
        return
    
    # Get folder path
    default_folder = "./cv"  # User's cv folder
    folder_path = input(f"Enter CV folder path (default: {default_folder}): ").strip()
    if not folder_path:
        folder_path = default_folder
    
    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        return
    
    # Configuration options
    print("\n📋 Upload Configuration:")
    recursive = input("Search subfolders recursively? (y/n, default: n): ").lower().strip() == 'y'
    parallel = input("Use parallel processing? (y/n, default: n): ").lower().strip() == 'y'
    max_workers = 3
    
    if parallel:
        try:
            max_workers = int(input("Number of parallel workers (default: 3): ") or "3")
            max_workers = max(1, min(max_workers, 5))  # Limit between 1-5
        except ValueError:
            max_workers = 3
        
        print("⚠️ Note: Parallel processing is faster but may hit API rate limits")
    
    # Initialize uploader and start processing
    uploader = BatchCVUploader(
        groq_api_key=api_key,
        qdrant_url=Config.QDRANT_URL,
        model_name=Config.GROQ_MODEL
    )
    
    # Start upload
    results = uploader.upload_from_folder(
        folder_path=folder_path,
        recursive=recursive,
        parallel=parallel,
        max_workers=max_workers
    )
    
    print("\n🎉 Batch upload completed!")

if __name__ == "__main__":
    main()