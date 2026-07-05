import os

def create_project_structure():
    """Ensure karta hai ki directory structure accurate ho."""
    folders = ['data', 'images', 'models', 'reports']
    for folder in folders:
        os.makedirs(folder, exist_ok=True)