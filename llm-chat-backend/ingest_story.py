#!/usr/bin/env python3
"""
Storybook ingestion script.
Downloads and ingests a story from Google Drive into the vector database.

Usage:
    python ingest_story.py --file path/to/story.txt
    python ingest_story.py --url "https://drive.google.com/file/d/FILE_ID/view"
    python ingest_story.py --text "Your story text here..."
"""
import argparse
import os
import sys
import requests
from pathlib import Path
from PyPDF2 import PdfReader

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from app.database import get_db_session, init_db
from app.services.vector_service import vector_search_service
from app.utils.text_utils import chunk_text, extract_metadata_from_chunk
from app.config import config
import json


def download_from_google_drive(file_id: str, output_path: str) -> bool:
    """
    Download a file from Google Drive.

    Args:
        file_id: Google Drive file ID
        output_path: Where to save the file

    Returns:
        True if successful, False otherwise
    """
    try:
        print(f"📥 Downloading file from Google Drive (ID: {file_id})...")

        # Google Drive download URL
        url = f"https://drive.google.com/uc?export=download&id={file_id}"

        session = requests.Session()
        response = session.get(url, stream=True)

        # Handle large files with confirmation token
        for key, value in response.cookies.items():
            if key.startswith('download_warning'):
                url = f"https://drive.google.com/uc?export=download&id={file_id}&confirm={value}"
                response = session.get(url, stream=True)
                break

        # Save file
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=32768):
                if chunk:
                    f.write(chunk)

        print(f"Downloaded to: {output_path}")
        return True

    except Exception as e:
        print(f"Error downloading file: {e}")
        return False


def extract_google_drive_id(url: str) -> str:
    """
    Extract file ID from Google Drive URL.

    Args:
        url: Google Drive URL

    Returns:
        File ID or empty string if not found
    """
    # Handle different Google Drive URL formats
    if '/file/d/' in url:
        # Format: https://drive.google.com/file/d/FILE_ID/view
        file_id = url.split('/file/d/')[1].split('/')[0]
        return file_id
    elif 'id=' in url:
        # Format: https://drive.google.com/open?id=FILE_ID
        file_id = url.split('id=')[1].split('&')[0]
        return file_id
    else:
        return ""


def ingest_story_from_file(file_path: str, clear_existing: bool = True) -> bool:
    """
    Ingest a story from a text or PDF file.

    Args:
        file_path: Path to the story file (.txt or .pdf)
        clear_existing: Whether to clear existing story chunks

    Returns:
        True if successful, False otherwise
    """
    try:
        # Read file
        print(f"\n📖 Reading story from: {file_path}")

        # Determine file type and read accordingly
        file_extension = file_path.lower().split('.')[-1]

        if file_extension == 'pdf':
            # Read PDF file
            print("📄 Detected PDF file, extracting text...")
            try:
                with open(file_path, 'rb') as f:
                    pdf_reader = PdfReader(f)
                    text_parts = []

                    print(f"📄 Processing {len(pdf_reader.pages)} pages...")
                    for page_num, page in enumerate(pdf_reader.pages, 1):
                        if page_num % 10 == 0:
                            print(f"   Processed {page_num}/{len(pdf_reader.pages)} pages...")
                        page_text = page.extract_text()
                        if page_text:
                            text_parts.append(page_text)

                    text = '\n'.join(text_parts)

                    if not text or len(text.strip()) == 0:
                        print(" PDF file contains no extractable text")
                        return False

                    print(f"✅ Extracted text from {len(pdf_reader.pages)} PDF pages")

            except Exception as e:
                print(f" Error reading PDF file: {e}")
                return False
        else:
            # Read as text file
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()

            if not text or len(text.strip()) == 0:
                print(" File is empty or contains no text")
                return False

        print(f" Read {len(text):,} characters")

        # Initialize database
        print("\n🔧 Initializing database...")
        init_db()

        with get_db_session() as db:
            # Clear existing chunks if requested
            if clear_existing:
                print("\n🗑️  Clearing existing story chunks...")
                deleted_count = vector_search_service.delete_all_story_chunks(db)
                print(f" Deleted {deleted_count} existing chunks")

            # Chunk the text
            print(f"\n✂️  Chunking text (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})...")
            chunks = chunk_text(
                text=text,
                chunk_size=config.CHUNK_SIZE,
                overlap=config.CHUNK_OVERLAP
            )

            print(f" Created {len(chunks)} chunks")

            # Prepare chunk data with metadata
            print("\n Preparing chunk metadata...")
            chunk_data = []
            for i, chunk_content in enumerate(chunks):
                metadata = extract_metadata_from_chunk(chunk_content, i)
                chunk_data.append({
                    "chunk_text": chunk_content,
                    "chunk_index": i,
                    "metadata": json.dumps(metadata)
                })

            # Store chunks with embeddings
            print("\n Generating embeddings and storing chunks...")
            print("⏳ This may take a few minutes for large stories...")

            stored_chunks = vector_search_service.store_story_chunks_batch(
                db=db,
                chunks=chunk_data
            )

            total_characters = sum(len(chunk) for chunk in chunks)

            print(f"\n{'='*60}")
            print(" INGESTION COMPLETE!")
            print(f"{'='*60}")
            print(f"Chunks created: {len(stored_chunks)}")
            print(f"Total characters: {total_characters:,}")
            print(f" Average chunk size: {total_characters / len(chunks):.0f} characters")
            print(f"{'='*60}\n")

            return True

    except Exception as e:
        print(f"\n Error during ingestion: {e}")
        import traceback
        traceback.print_exc()
        return False


def ingest_story_from_text(text: str, clear_existing: bool = True) -> bool:
    """
    Ingest a story from text string.

    Args:
        text: Story text
        clear_existing: Whether to clear existing story chunks

    Returns:
        True if successful, False otherwise
    """
    try:
        # Save to temporary file
        temp_file = "temp_story.txt"
        with open(temp_file, 'w', encoding='utf-8') as f:
            f.write(text)

        # Ingest from file
        result = ingest_story_from_file(temp_file, clear_existing)

        # Clean up
        if os.path.exists(temp_file):
            os.remove(temp_file)

        return result

    except Exception as e:
        print(f"Error: {e}")
        return False


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Ingest a storybook into the vector database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest from local file
  python ingest_story.py --file storybook/alice_in_wonderland.txt

  # Ingest from Google Drive URL
  python ingest_story.py --url "https://drive.google.com/file/d/15v-AScmBRELOnALGuyFWnV6XSmQGHevn/view"

  # Ingest from text
  python ingest_story.py --text "Once upon a time..."

  # Keep existing chunks (don't clear)
  python ingest_story.py --file story.txt --no-clear
        """
    )

    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--file', '-f',
        type=str,
        help='Path to story text file'
    )
    input_group.add_argument(
        '--url', '-u',
        type=str,
        help='Google Drive URL to download story from'
    )
    input_group.add_argument(
        '--text', '-t',
        type=str,
        help='Story text directly as string'
    )

    # Options
    parser.add_argument(
        '--no-clear',
        action='store_true',
        help='Do not clear existing story chunks before ingesting'
    )

    args = parser.parse_args()

    print("\n" + "="*60)
    print("📚 STORYBOOK INGESTION TOOL")
    print("="*60)

    # Validate configuration
    try:
        config.validate()
    except Exception as e:
        print(f"\n Configuration error: {e}")
        print("Please ensure your .env file is properly configured")
        return 1

    clear_existing = not args.no_clear

    # Handle different input methods
    if args.file:
        # Ingest from file
        if not os.path.exists(args.file):
            print(f"\n File not found: {args.file}")
            return 1

        success = ingest_story_from_file(args.file, clear_existing)

    elif args.url:
        # Download from Google Drive and ingest
        file_id = extract_google_drive_id(args.url)

        if not file_id:
            print(f"\n Could not extract file ID from URL: {args.url}")
            print("Please ensure the URL is in one of these formats:")
            print("  - https://drive.google.com/file/d/FILE_ID/view")
            print("  - https://drive.google.com/open?id=FILE_ID")
            return 1

        # Create storybook directory if it doesn't exist
        os.makedirs("storybook", exist_ok=True)
        output_path = "storybook/downloaded_story.txt"

        # Download file
        if download_from_google_drive(file_id, output_path):
            success = ingest_story_from_file(output_path, clear_existing)
        else:
            success = False

    elif args.text:
        # Ingest from text string
        success = ingest_story_from_text(args.text, clear_existing)

    else:
        print("\n No input method specified")
        parser.print_help()
        return 1

    # Return status
    if success:
        print("Story ingestion completed successfully!")
        print("You can now use Story Mode to ask questions about the story.\n")
        return 0
    else:
        print(" Story ingestion failed. Please check the errors above.\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
