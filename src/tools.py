# src/tools.py

import os
import requests
import json
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from langchain.agents import tool 

# Load environment variables from .env file
load_dotenv()

@tool # <-- ADD DECORATOR
def search_the_web(query: str):
    """
    Uses the Brave Search API to search the web for a given query.
    Returns a string with the search results.
    """
    print(f"--- Executing Search: {query} ---")
    brave_api_key = os.getenv("BRAVE_API_KEY")
    if not brave_api_key:
        return "Error: Brave API key not found."

    url = f"https://api.search.brave.com/res/v1/web/search?q={query}"
    headers = {
        "X-Subscription-Token": brave_api_key,
        "Accept": "application/json"
    }

    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()  # Raises an HTTPError for bad responses (4xx or 5xx)
        
        results = response.json()
        
        # We'll format the results into a simple string for the LLM to read
        if 'web' in results and 'results' in results['web']:
            formatted_results = []
            for i, result in enumerate(results['web']['results'][:5]): # Get top 5 results
                formatted_results.append(
                    f"{i+1}. Title: {result.get('title', 'N/A')}\n"
                    f"   URL: {result.get('url', 'N/A')}\n"
                    f"   Snippet: {result.get('description', 'N/A')}"
                )
            return "\n\n".join(formatted_results)
        else:
            return "No web results found."

    except requests.exceptions.RequestException as e:
        return f"Error during web search: {e}"

# You can test this function directly
if __name__ == '__main__':
    search_results = search_the_web("Best cafés in Xalapa, Veracruz")
    print(search_results)


@tool # <-- ADD DECORATOR
def scrape_website_text(url: str):
    """
    Scrapes the text content from a given URL.
    Returns the clean text content of the page body.
    """
    print(f"--- Scraping URL: {url} ---")
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.447'    
	}

    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')

        # Remove script and style elements
        for script_or_style in soup(['script', 'style']):
            script_or_style.decompose()

        # Get text, using a space as a separator and stripping whitespace
        text = soup.body.get_text(separator=' ', strip=True)

        # Limit the text length to avoid overwhelming the LLM
        return text[:4000] # Return the first 4000 characters

    except requests.exceptions.RequestException as e:
        return f"Error during website scraping: {e}"

# You can add a test for this in the __main__ block as well
if __name__ == '__main__':
    # ... (keep the search test) ...
    scraped_text = scrape_website_text("https://en.wikipedia.org/wiki/Xalapa")
    print("\n--- SCRAPED TEXT ---")
    print(scraped_text)


# ... (at the end of the file)

# Since this tool needs the LLM, we'll pass it in.
# We will initialize the LLM in main.py and provide it when we create the tool.
@tool
def draft_email(contact_name: str, company_name: str, product_description: str, llm):
    """
    Drafts a personalized outreach email to a specific contact at a company.
    Use this when you have found a suitable contact person and are ready to prepare the outreach.
    """
    print(f"--- Drafting email for {contact_name} at {company_name} ---")
    
    prompt = f"""
    Draft a friendly but professional sales outreach email.
    
    My Product: {product_description}
    Contact Name: {contact_name}
    Company Name: {company_name}
    
    The email should be concise, personalized, and end with a clear call to action (e.g., asking for a brief 15-minute call).
    Do not use generic phrases. Make it sound like it was written by a human.
    """
    
    # Use the LLM to generate the email draft
    email_draft = llm.invoke(prompt)
    return email_draft.content


