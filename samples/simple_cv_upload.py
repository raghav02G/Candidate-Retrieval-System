#!/usr/bin/env python3
"""
Simple CV Folder Upload Script
Quick and easy way to upload all CVs from your 'cv' folder
"""

import os
import sys
from pathlib import Path
import time
from dotenv import load_dotenv
load_dotenv()

# Add the main module to path
sys.path.append(str(Path(__file__).parent))

from cv_rag_system import CVMatcher

def upload_cv_folder(cv_folder_path="./cv", groq_api_key=None):
    """
    Upload all CV files from the specified folder
    
    Args:
        cv_folder_path: Path to folder containing CV files (default: "./cv")
        groq_api_key: Your Groq API key (will prompt if not provided)
    """
    
    print("🚀 Simple CV Folder Upload")
    print("=" * 40)
    
    # Get API key
    if not groq_api_key:
        groq_api_key = input("Enter your Groq API key: ").strip()
        if not groq_api_key:
            print("❌ API key required!")
            return
    
    # Check if folder exists
    cv_folder = Path(cv_folder_path)
    if not cv_folder.exists():
        print(f"❌ Folder not found: {cv_folder_path}")
        return
    
    # Find all CV files
    supported_extensions = ['.pdf', '.docx', '.doc', '.txt']
    cv_files = []
    
    for ext in supported_extensions:
        cv_files.extend(cv_folder.glob(f"*{ext}"))
    
    cv_files = sorted(cv_files)
    
    if not cv_files:
        print(f"❌ No CV files found in {cv_folder_path}")
        print(f"   Looking for: {', '.join(supported_extensions)}")
        return
    
    print(f"\n📁 Found {len(cv_files)} CV files:")
    for i, cv_file in enumerate(cv_files, 1):
        print(f"   {i}. {cv_file.name}")
    
    # Confirm upload
    confirm = input(f"\n🚀 Upload {len(cv_files)} CV files? (y/n): ").lower().strip()
    if confirm != 'y':
        print("❌ Upload cancelled")
        return
    
    # Initialize matcher
    print("\n🔧 Initializing CV matcher...")
    try:
        matcher = CVMatcher(
            groq_api_key=groq_api_key,
            model_name="moonshotai/kimi-k2-instruct-0905"  # Fast and reliable
        )
        print("✅ CV matcher initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        return
    
    # Process files
    successful = 0
    failed = 0
    start_time = time.time()
    
    print(f"\n🔄 Processing {len(cv_files)} CV files...")
    print("-" * 50)
    
    for i, cv_file in enumerate(cv_files, 1):
        print(f"[{i}/{len(cv_files)}] Processing: {cv_file.name[:50]}...", end=" ")
        
        try:
            success = matcher.process_cv(str(cv_file))
            
            if success:
                print("✅")
                successful += 1
            else:
                print("❌ Failed")
                failed += 1
                
        except Exception as e:
            print(f"❌ Error: {str(e)[:30]}...")
            failed += 1
        
        # Small delay to avoid overwhelming the API
        time.sleep(0.5)
    
    # Summary
    end_time = time.time()
    processing_time = end_time - start_time
    
    print("-" * 50)
    print("📊 UPLOAD SUMMARY")
    print("-" * 50)
    print(f"✅ Successful: {successful}")
    print(f"❌ Failed: {failed}")
    print(f"📊 Total: {len(cv_files)}")
    print(f"⏱️  Time: {processing_time:.1f} seconds")
    print(f"🎯 Success rate: {(successful/len(cv_files)*100):.1f}%")
    print("-" * 50)
    
    if successful > 0:
        print("🎉 Upload completed! Your CVs are now searchable in the system.")
    
    return successful, failed

def test_search_after_upload(groq_api_key):
    """Test search functionality after upload"""
    print("\n🔍 Testing search functionality...")
    
    try:
        matcher = CVMatcher(groq_api_key=groq_api_key)
        
        # Simple test search
        candidates = matcher.find_best_candidates(
            job_description="Python developer with experience",
            required_skills=["Python"],
            top_k=10
        )
        
        if candidates:
            print(f"✅ Search working! Found {len(candidates)} candidates")
            print("📋 Sample results:")
            for i, candidate in enumerate(candidates):
                print(f"   {i}. {candidate.get('name', 'Unknown')} - {candidate.get('years_experience', 0)} years")
        else:
            print("⚠️ Search working but no candidates matched")
            
    except Exception as e:
        print(f"❌ Search test failed: {e}")

if __name__ == "__main__":
    # Simple usage
    print("Welcome! This script will upload all CVs from your 'cv' folder")
    
    # Check if cv folder exists in current directory
    if os.path.exists("./cv"):
        folder_path = "./cv"
        print(f"✅ Found CV folder: {folder_path}")
    else:
        folder_path = input("Enter path to your CV folder: ").strip()
        if not folder_path:
            folder_path = "./cv"
    
    # Get API key
    api_key = os.getenv("GROQ_API_KEY")
    print(api_key)
    if not api_key:
        print("\n🔑 You need a Groq API key (free at https://console.groq.com/)")
        api_key = input("Enter your Groq API key: ").strip()
    
    if api_key:
    #     # Upload CVs
    #     successful, failed = upload_cv_folder(folder_path, api_key)
        
    #     # Test search if upload was successful
    #     if successful > 0:
    #         test_search = input("\n🔍 Test search functionality? (y/n): ").lower().strip()
    #         if test_search == 'y':
    #             test_search_after_upload(api_key)
        test_search = input("\n🔍 Test search functionality? (y/n): ").lower().strip()
        if test_search == 'y':
                test_search_after_upload(api_key)
    else:
        print("❌ API key required to proceed")