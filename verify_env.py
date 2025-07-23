import os
from dotenv import load_dotenv

# Load the variables from the .env file
load_dotenv()

print("--- Verifying Environment Variables ---")

# Check for Google API Key
google_key = os.getenv("GOOGLE_API_KEY")
if google_key:
    print("✅ GOOGLE_API_KEY: Loaded successfully.")
else:
    print("❌ GOOGLE_API_KEY: Not found.")

# Check for Brave API Key
brave_key = os.getenv("BRAVE_API_KEY")
if brave_key:
    print("✅ BRAVE_API_KEY: Loaded successfully.")
else:
    print("❌ BRAVE_API_KEY: Not found.")


